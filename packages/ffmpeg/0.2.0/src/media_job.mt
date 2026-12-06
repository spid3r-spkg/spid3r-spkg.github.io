// job.mt — Live progress reporting, cooperative cancellation, and managed media jobs.
//
// Executes FFmpeg plans either synchronously (via ffmpeg/core.run) or
// asynchronously/with live progress & cancellation (via detached spawn_process
// + `-progress <file>` polling + PID termination). Zero raw FFmpeg flags leak
// out of this module.

import "core" as ffcore;
import "progress" as ffprogress;
import "media_types" as types;
import { ProgressEvent, MediaResult } from "media_types";
import "media_backend" as backend;

/// Thread-safe cooperative cancellation token shared between caller and MediaJob.
public class CancelToken {
    let state: any;

    fn new() {
        self.state = mutex(map("cancelled", false, "pid", 0));
    }

    /// Signal cancellation. Safe to call multiple times from any task.
    public fn cancel(self) {
        self.state.with(fn(st) {
            st.set("cancelled", true);
            return st;
        });
    }

    /// True once cancel() has been invoked.
    public fn is_cancelled(self) -> bool {
        return bool(self.state.query(fn(st) { return st["cancelled"]; }));
    }

    /// Internal: record the OS process ID for immediate termination on cancel.
    public fn _set_pid(self, pid: int) {
        self.state.with(fn(st) {
            st.set("pid", int(pid));
            return st;
        });
    }

    /// Internal: read the tracked OS process ID (0 if not spawned/finished).
    public fn _pid(self) -> int {
        return int(self.state.query(fn(st) { return st["pid"]; }));
    }
}

/// Create a fresh cooperative CancelToken.
public fn cancel_token() -> CancelToken {
    return new CancelToken();
}

/// Parse raw FFmpeg `-progress` key=value text into a typed ProgressEvent.
/// Exposed publicly for unit testing and custom progress tooling.
public fn parse_progress_snapshot(text: string, total_duration: float) -> ProgressEvent {
    let prog = ffcore.parse_progress(string(text));
    let done_sec = 0.0;
    if prog.has("out_time_us") {
        done_sec = ffcore.to_f(prog["out_time_us"]) / 1000000.0;
    } elif prog.has("out_time_ms") {
        done_sec = ffcore.to_f(prog["out_time_ms"]) / 1000000.0;
    } elif prog.has("out_time") {
        let pt = ffcore.parse_time(string(prog["out_time"]));
        if pt.is_ok() {
            done_sec = float(pt.unwrap());
        }
    }
    if done_sec < 0.0 {
        done_sec = 0.0;
    }

    let pct = -1;
    if total_duration > 0.0 {
        pct = ffcore.percent(done_sec, total_duration);
    }

    let speed_f = 0.0;
    if prog.has("speed") {
        speed_f = ffcore.parse_rate(string(prog["speed"]));
    }

    let eta_sec = -1.0;
    if total_duration > 0.0 and speed_f > 0.0 {
        eta_sec = (total_duration - done_sec) / speed_f;
        if eta_sec < 0.0 {
            eta_sec = 0.0;
        }
    }

    let fps_f = if prog.has("fps") { ffcore.to_f(prog["fps"]) } else { 0.0 };
    let frame_i = if prog.has("frame") { ffcore.to_i(prog["frame"]) } else { 0 };
    let size_i = if prog.has("total_size") { ffcore.to_i(prog["total_size"]) } else { 0 };
    let br_f = if prog.has("bitrate") { ffcore.to_f(prog["bitrate"]) } else { 0.0 };
    let finished = prog.has("progress") and string(prog["progress"]) == "end";
    if finished and total_duration > 0.0 {
        pct = 100;
        eta_sec = 0.0;
    }

    return new ProgressEvent(
        pct,
        done_sec,
        total_duration,
        fps_f,
        speed_f,
        eta_sec,
        frame_i,
        size_i,
        br_f,
        finished
    );
}

fn _temp_base() -> string {
    let dir = ".";
    let t1 = env("TEMP");
    if t1.is_some() and len(string(t1.unwrap()).trim()) > 0 {
        dir = string(t1.unwrap()).trim();
    } else {
        let t2 = env("TMP");
        if t2.is_some() and len(string(t2.unwrap()).trim()) > 0 {
            dir = string(t2.unwrap()).trim();
        }
    }
    let tag = string(now_ms());
    try {
        let rb = random_bytes(4);
        if rb.is_ok() {
            let bs = rb.unwrap().to_list();
            let parts = list();
            for b in bs {
                parts.push(string(b));
            }
            tag = tag + "-" + join(parts, "");
        }
    } catch (_e) {}
    return path_join(dir, "spid3r-media-" + tag);
}

fn _is_pid_running(pid: int) -> bool {
    if pid <= 0 {
        return false;
    }
    if ffcore.is_windows() {
        let res = exec_capture("tasklist", list("/FI", "PID eq " + string(pid), "/FO", "CSV", "/NH"), null);
        if res.is_err() {
            return false;
        }
        let cap = res.unwrap();
        let out = string(cap["stdout"]);
        return out.contains("\"" + string(pid) + "\"");
    }
    let res = exec_capture("kill", list("-0", string(pid)), null);
    if res.is_err() {
        return false;
    }
    return int(res.unwrap()["code"]) == 0;
}

fn _kill_pid(pid: int) {
    if pid <= 0 {
        return;
    }
    if ffcore.is_windows() {
        try {
            let _ = exec_capture("taskkill", list("/PID", string(pid), "/T", "/F"), null);
        } catch (_e) {}
    } else {
        try {
            let _ = exec_capture("kill", list("-TERM", string(pid)), null);
            sleep_ms(150);
            if _is_pid_running(pid) {
                let _ = exec_capture("kill", list("-KILL", string(pid)), null);
            }
        } catch (_e2) {}
    }
}

fn _safe_remove(path: string) {
    try {
        if file_exists(path) {
            let _ = remove_file(path);
        }
    } catch (_e) {}
}

fn _escape_ffreport_path(path: string) -> string {
    // FFREPORT uses ':' to separate key=value pairs, so escape ':' and '\'
    let s = string(path).replace("\\", "/");
    return s.replace(":", "\\:");
}

/// Handle for an active or finished asynchronous media processing job.
public class MediaJob {
    let shared: any;
    let token: CancelToken;
    let worker: any;

    fn new(token: CancelToken, total_sec: float) {
        self.token = token;
        self.shared = mutex(map(
            "status", "running",
            "progress", types.empty_progress(total_sec),
            "result", null
        ));
        self.worker = null;
    }

    public fn _attach_worker(self, task_handle) {
        self.worker = task_handle;
    }

    public fn _update_progress(self, ev: ProgressEvent) {
        self.shared.with(fn(st) {
            st.set("progress", ev);
            return st;
        });
    }

    public fn _finish(self, res: MediaResult) {
        self.shared.with(fn(st) {
            st.set("status", res.status);
            st.set("result", res);
            if res.progress != null {
                st.set("progress", res.progress);
            }
            return st;
        });
    }

    /// Current lifecycle state: "running", "completed", "cancelled", or "failed".
    public fn status(self) -> string {
        return string(self.shared.query(fn(st) { return st["status"]; }));
    }

    /// Latest live ProgressEvent snapshot.
    public fn progress(self) -> ProgressEvent {
        return self.shared.query(fn(st) { return st["progress"]; });
    }

    /// Request immediate cancellation of this media job.
    public fn cancel(self) -> bool {
        self.token.cancel();
        let pid = self.token._pid();
        if pid > 0 {
            _kill_pid(pid);
        }
        return true;
    }

    /// Block until the job finishes and return Result<MediaResult, string>.
    public fn wait(self) {
        if self.worker != null {
            try {
                self.worker.join();
            } catch (_e) {}
        }
        let res = self.shared.query(fn(st) { return st["result"]; });
        if res == null {
            return err("media job terminated without producing a result");
        }
        return ok(res);
    }
}

/// Execute a validated FFmpeg plan synchronously with live progress & cancellation support.
///
/// `exec_opts`:
///   overwrite         bool (default true)
///   on_progress       fn(ProgressEvent) optional live progress callback
///   cancel_token      CancelToken optional cooperative cancellation token
///   poll_ms           int (default 100) live progress polling interval
///   cleanup_on_cancel bool (default true) remove partial output if cancelled
///   _job              internal MediaJob handle for live status updates
public fn execute_plan(plan: map, exec_opts = null) {
    let o = if exec_opts != null and type_of(exec_opts) == "map" { exec_opts } else { map() };
    let argv = plan["argv"];
    let out_path = string(plan["output"]);
    let primary_in = if plan.has("primary_input") { string(plan["primary_input"]) } else { "" };
    let overwrite = if o.has("overwrite") and o["overwrite"] != null { bool(o["overwrite"]) } else { true };
    let on_progress = if o.has("on_progress") { o["on_progress"] } else { null };
    let token = if o.has("cancel_token") { o["cancel_token"] } else { null };
    let job_ref = if o.has("_job") { o["_job"] } else { null };
    let cleanup_on_cancel = if o.has("cleanup_on_cancel") and o["cleanup_on_cancel"] != null {
        bool(o["cleanup_on_cancel"])
    } else {
        true
    };

    if token != null and token.is_cancelled() {
        let cancelled = new MediaResult(false, "cancelled", out_path, -1, 0, "cancelled before start", types.empty_progress(0.0));
        if job_ref != null {
            job_ref._finish(cancelled);
        }
        return ok(cancelled);
    }

    let bin_path = ffcore.resolve_binary("ffmpeg");
    if len(bin_path) == 0 {
        let msg = "ffmpeg binary not found (install FFmpeg, set FFMPEG_PATH, or call media.set_ffmpeg_path(path))";
        if job_ref != null {
            job_ref._finish(new MediaResult(false, "failed", out_path, -1, 0, msg, types.empty_progress(0.0)));
        }
        return err(msg);
    }

    let total_sec = 0.0;
    if len(primary_in) > 0 and file_exists(primary_in) {
        total_sec = ffprogress.duration_for_tracking(primary_in);
    }

    // Fast path: synchronous run with no live progress callback, no cancel token, and no async job.
    if on_progress == null and token == null and job_ref == null {
        let res = ffcore.run(argv, map("overwrite", overwrite, "progress", true, "loglevel", "error"));
        if res.is_err() {
            return err(string(res.unwrap_err()));
        }
        let cap = res.unwrap();
        let prog = parse_progress_snapshot(string(cap["stdout"]), total_sec);
        let ok_flag = bool(cap["ok"]);
        let status = if ok_flag { "completed" } else { "failed" };
        let err_msg = if ok_flag { "" } else { backend.extract_error_summary(string(cap["stderr"])) };
        return ok(new MediaResult(
            ok_flag,
            status,
            out_path,
            int(cap["code"]),
            int(cap["duration_ms"]),
            err_msg,
            prog
        ));
    }

    // Live path: detached subprocess with `-progress <file>` polling, FFREPORT stderr capture, and PID cancellation.
    let base = _temp_base();
    let prog_file = base + ".progress";
    let log_file = base + ".log";
    let poll_ms = if o.has("poll_ms") and o["poll_ms"] != null { int(o["poll_ms"]) } else { 100 };
    if poll_ms < 25 {
        poll_ms = 25;
    }

    let full = list("-hide_banner", "-nostdin", "-loglevel", "error", "-nostats");
    if overwrite {
        full.push("-y");
    } else {
        full.push("-n");
    }
    full.push("-progress");
    full.push(prog_file);
    for a in argv {
        full.push(string(a));
    }

    let env_map = map("FFREPORT", "file=" + _escape_ffreport_path(log_file) + ":level=24");
    let t0 = now_ms();
    let sp = spawn_process(bin_path, full, map("detached", true, "hidden", true, "env", env_map));
    if sp.is_err() {
        let msg = "failed to spawn ffmpeg: " + string(sp.unwrap_err());
        if job_ref != null {
            job_ref._finish(new MediaResult(false, "failed", out_path, -1, 0, msg, types.empty_progress(total_sec)));
        }
        return err(msg);
    }

    let pid = int(sp.unwrap());
    if token != null {
        token._set_pid(pid);
    }

    let last_ev = types.empty_progress(total_sec);
    let last_len = 0;
    let was_cancelled = false;
    let monitoring = true;

    while monitoring {
        if token != null and token.is_cancelled() {
            was_cancelled = true;
            _kill_pid(pid);
            break;
        }
        if file_exists(prog_file) {
            let rf = read_file(prog_file);
            if rf.is_ok() {
                let txt = string(rf.unwrap());
                if len(txt) != last_len {
                    last_len = len(txt);
                    last_ev = parse_progress_snapshot(txt, total_sec);
                    if job_ref != null {
                        job_ref._update_progress(last_ev);
                    }
                    if on_progress != null {
                        try {
                            on_progress(last_ev);
                        } catch (_cb_e) {}
                    }
                }
            }
        }
        if not _is_pid_running(pid) {
            break;
        }
        sleep_ms(poll_ms);
    }

    // Final progress read after process exit
    if not was_cancelled and file_exists(prog_file) {
        let rf2 = read_file(prog_file);
        if rf2.is_ok() {
            let txt2 = string(rf2.unwrap());
            if len(txt2) != last_len {
                last_ev = parse_progress_snapshot(txt2, total_sec);
                if job_ref != null {
                    job_ref._update_progress(last_ev);
                }
                if on_progress != null {
                    try {
                        on_progress(last_ev);
                    } catch (_cb_e2) {}
                }
            }
        }
    }

    let elapsed = now_ms() - t0;
    let log_text = "";
    if file_exists(log_file) {
        let lf = read_file(log_file);
        if lf.is_ok() {
            log_text = string(lf.unwrap());
        }
    }

    _safe_remove(prog_file);
    _safe_remove(log_file);
    if token != null {
        token._set_pid(0);
    }

    if was_cancelled {
        if cleanup_on_cancel {
            _safe_remove(out_path);
        }
        let res_c = new MediaResult(false, "cancelled", out_path, -1, elapsed, "operation cancelled", last_ev);
        if job_ref != null {
            job_ref._finish(res_c);
        }
        return ok(res_c);
    }

    let ok_flag = last_ev.finished and file_exists(out_path);
    let status = if ok_flag { "completed" } else { "failed" };
    let code = if ok_flag { 0 } else { 1 };
    let err_msg = if ok_flag { "" } else { backend.extract_error_summary(log_text) };
    let final_res = new MediaResult(ok_flag, status, out_path, code, elapsed, err_msg, last_ev);
    if job_ref != null {
        job_ref._finish(final_res);
    }
    return ok(final_res);
}

/// Start a validated FFmpeg plan asynchronously and return ok(MediaJob).
public fn start_plan(plan: map, exec_opts = null) {
    let o = if exec_opts != null and type_of(exec_opts) == "map" {
        let cp = map();
        for (k, v) in exec_opts {
            cp.set(k, v);
        }
        cp
    } else {
        map()
    };
    let tok = if o.has("cancel_token") and o["cancel_token"] != null {
        o["cancel_token"]
    } else {
        cancel_token()
    };
    o.set("cancel_token", tok);
    let primary_in = if plan.has("primary_input") { string(plan["primary_input"]) } else { "" };
    let total_sec = 0.0;
    if len(primary_in) > 0 and file_exists(primary_in) {
        total_sec = ffprogress.duration_for_tracking(primary_in);
    }
    let mj = new MediaJob(tok, total_sec);
    o.set("_job", mj);
    let handle = spawn(fn() {
        let r = execute_plan(plan, o);
        if r.is_err() {
            mj._finish(new MediaResult(false, "failed", string(plan["output"]), -1, 0, string(r.unwrap_err()), types.empty_progress(total_sec)));
        }
    });
    mj._attach_worker(handle);
    return ok(mj);
}
