// muxer.mt — High-level media muxing API (MP4, MKV, MOV, WebM, TS, ...).
//
// Lets developers combine separate video, audio, and subtitle streams into
// any supported container with stream copy (default) or selective transcoding,
// language/title metadata, live progress callbacks, and cancellation.

import "media_backend" as backend;
import "media_job" as job;

fn _merge_track_opts(kind: string, path: string, opts) -> map {
    let t = map("kind", kind, "path", string(path));
    if opts != null and type_of(opts) == "map" {
        for (k, v) in opts {
            t.set(string(k), v);
        }
    }
    return t;
}

/// Fluent multi-stream media muxer.
///
/// Example:
///   media.muxer()
///       .add_video("video.h264")
///       .add_audio("audio.aac")
///       .container("mp4")
///       .save("output.mp4");
public class MediaMuxer {
    let tracks: list;
    let container_name: string;
    let faststart_flag: bool;
    let shortest_flag: bool;
    let overwrite_flag: bool;
    let meta_tags: map;
    let progress_cb: any;
    let token: any;

    fn new() {
        self.tracks = list();
        self.container_name = "";
        self.faststart_flag = true;
        self.shortest_flag = false;
        self.overwrite_flag = true;
        self.meta_tags = map();
        self.progress_cb = null;
        self.token = null;
    }

    /// Add a video track (elementary .h264/.h265 or container file).
    /// opts: stream_index, codec ("copy"|"h264"|"h265"|...), bitrate, quality,
    ///       fps, input_fps, resolution, width, height, language, title.
    public fn add_video(self, path: string, opts = null) {
        self.tracks.push(_merge_track_opts("video", path, opts));
        return self;
    }

    /// Add an audio track (elementary .aac/.mp3/.wav/.flac or container file).
    /// opts: stream_index, codec ("copy"|"aac"|"mp3"|"opus"|...), bitrate,
    ///       quality, sample_rate, channels, language, title.
    public fn add_audio(self, path: string, opts = null) {
        self.tracks.push(_merge_track_opts("audio", path, opts));
        return self;
    }

    /// Add a subtitle track (.srt, .vtt, .ass, or container subtitle stream).
    /// opts: stream_index, codec, language, title.
    public fn add_subtitle(self, path: string, opts = null) {
        self.tracks.push(_merge_track_opts("subtitle", path, opts));
        return self;
    }

    /// Explicitly choose output container ("mp4", "mkv", "mov", "webm", "ts", ...).
    public fn container(self, format_name: string) {
        self.container_name = string(format_name);
        return self;
    }

    /// Enable/disable MP4/MOV faststart moov atom placement (default true).
    public fn faststart(self, enabled: bool) {
        self.faststart_flag = bool(enabled);
        return self;
    }

    /// End output when the shortest input stream ends (default false).
    public fn shortest(self, enabled: bool) {
        self.shortest_flag = bool(enabled);
        return self;
    }

    /// Overwrite output file if it already exists (default true).
    public fn overwrite(self, enabled: bool) {
        self.overwrite_flag = bool(enabled);
        return self;
    }

    /// Attach a container-level metadata tag (e.g. title, author, comment).
    public fn tag(self, key: string, value: string) {
        self.meta_tags.set(string(key), string(value));
        return self;
    }

    /// Register a live progress callback: fn(ev: ProgressEvent).
    public fn on_progress(self, cb) {
        self.progress_cb = cb;
        return self;
    }

    /// Attach a cooperative CancelToken for mid-mux cancellation.
    public fn with_cancel(self, cancel_tok) {
        self.token = cancel_tok;
        return self;
    }

    fn _build_spec(self, out_path: string, check_exists: bool) -> map {
        return map(
            "tracks", self.tracks,
            "output", string(out_path),
            "container", self.container_name,
            "faststart", self.faststart_flag,
            "shortest", self.shortest_flag,
            "metadata", self.meta_tags,
            "check_exists", check_exists
        );
    }

    fn _exec_opts(self) -> map {
        return map(
            "overwrite", self.overwrite_flag,
            "on_progress", self.progress_cb,
            "cancel_token", self.token
        );
    }

    /// Inspect the resolved execution plan without running FFmpeg (useful for dry-run/testing).
    public fn plan(self, out_path: string, check_exists: bool = false) {
        return backend.build_mux_plan(self._build_spec(out_path, check_exists));
    }

    /// Execute the mux synchronously and return Result<MediaResult, string>.
    public fn save(self, out_path: string) {
        let pr = backend.build_mux_plan(self._build_spec(out_path, true));
        if pr.is_err() {
            return pr;
        }
        return job.execute_plan(pr.unwrap(), self._exec_opts());
    }

    /// Start the mux asynchronously and return Result<MediaJob, string>.
    public fn start(self, out_path: string) {
        let pr = backend.build_mux_plan(self._build_spec(out_path, true));
        if pr.is_err() {
            return pr;
        }
        return job.start_plan(pr.unwrap(), self._exec_opts());
    }
}

/// Create a new fluent MediaMuxer.
public fn muxer() -> MediaMuxer {
    return new MediaMuxer();
}

/// One-call helper to merge a video stream and an audio stream into a container
/// (e.g. H.264 + AAC -> MP4 or MKV) using lossless stream copy by default.
/// opts: container, video_codec, audio_codec, shortest, faststart, overwrite,
///       on_progress, cancel_token, video_opts, audio_opts.
public fn mux(video_path: string, audio_path: string, out_path: string, opts = null) {
    let m = muxer();
    let vopts = map();
    let aopts = map();
    if opts != null and type_of(opts) == "map" {
        if opts.has("video_opts") and type_of(opts["video_opts"]) == "map" {
            vopts = opts["video_opts"];
        }
        if opts.has("audio_opts") and type_of(opts["audio_opts"]) == "map" {
            aopts = opts["audio_opts"];
        }
        if opts.has("video_codec") and opts["video_codec"] != null {
            vopts.set("codec", string(opts["video_codec"]));
        }
        if opts.has("audio_codec") and opts["audio_codec"] != null {
            aopts.set("codec", string(opts["audio_codec"]));
        }
        if opts.has("container") and opts["container"] != null {
            m.container(string(opts["container"]));
        }
        if opts.has("shortest") and opts["shortest"] != null {
            m.shortest(bool(opts["shortest"]));
        }
        if opts.has("faststart") and opts["faststart"] != null {
            m.faststart(bool(opts["faststart"]));
        }
        if opts.has("overwrite") and opts["overwrite"] != null {
            m.overwrite(bool(opts["overwrite"]));
        }
        if opts.has("on_progress") and opts["on_progress"] != null {
            m.on_progress(opts["on_progress"]);
        }
        if opts.has("cancel_token") and opts["cancel_token"] != null {
            m.with_cancel(opts["cancel_token"]);
        }
    }
    m.add_video(video_path, vopts);
    m.add_audio(audio_path, aopts);
    return m.save(out_path);
}

/// Losslessly repackage (remux) an existing media file into another container
/// (e.g. MKV -> MP4, TS -> MKV) without re-encoding video or audio.
public fn remux(in_path: string, out_path: string, opts = null) {
    let spec = map(
        "input", string(in_path),
        "output", string(out_path),
        "video", map("codec", "copy"),
        "audio", map("codec", "copy"),
        "check_exists", true
    );
    let exec_opts = map();
    if opts != null and type_of(opts) == "map" {
        if opts.has("container") and opts["container"] != null {
            spec.set("container", string(opts["container"]));
        }
        if opts.has("faststart") and opts["faststart"] != null {
            spec.set("faststart", bool(opts["faststart"]));
        }
        if opts.has("overwrite") and opts["overwrite"] != null {
            exec_opts.set("overwrite", bool(opts["overwrite"]));
        }
        if opts.has("on_progress") and opts["on_progress"] != null {
            exec_opts.set("on_progress", opts["on_progress"]);
        }
        if opts.has("cancel_token") and opts["cancel_token"] != null {
            exec_opts.set("cancel_token", opts["cancel_token"]);
        }
    }
    let pr = backend.build_encode_plan(spec);
    if pr.is_err() {
        return pr;
    }
    return job.execute_plan(pr.unwrap(), exec_opts);
}
