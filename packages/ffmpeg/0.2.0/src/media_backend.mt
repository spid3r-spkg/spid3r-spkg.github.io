// backend_ffmpeg.mt — Internal FFmpeg backend adapter for the Spid3r Media API.
//
// Translates high-level semantic mux/encode plans into validated FFmpeg argv
// lists via the `ffmpeg` package (`ffmpeg/builder`, `ffmpeg/core`,
// `ffmpeg/presets`). All FFmpeg-specific flags, encoder names, bitstream
// filters, and stream mappings stay strictly encapsulated inside this module.

import "core" as ffcore;
import "builder" as ffbuilder;
import "presets" as ffpresets;
import "media_formats" as formats;

/// Check whether the underlying ffmpeg/ffprobe backend is available.
public fn check_backend() {
    return ffcore.check_available();
}

/// True when the ffmpeg binary is resolvable.
public fn is_available() -> bool {
    return len(ffcore.resolve_binary("ffmpeg")) > 0;
}

/// Override the ffmpeg binary path for this process.
public fn set_ffmpeg_path(path: string) -> bool {
    return ffcore.use_binary("ffmpeg", string(path));
}

/// Override the ffprobe binary path for this process.
public fn set_ffprobe_path(path: string) -> bool {
    return ffcore.use_binary("ffprobe", string(path));
}

fn _has_opt(m: map, key: string) -> bool {
    return m != null and m.has(key) and m[key] != null;
}

fn _str_opt(m: map, key: string, fallback: string = "") -> string {
    if _has_opt(m, key) {
        let s = string(m[key]).trim();
        if len(s) > 0 {
            return s;
        }
    }
    return fallback;
}

fn _bool_opt(m: map, key: string, fallback: bool = false) -> bool {
    if _has_opt(m, key) {
        return bool(m[key]);
    }
    return fallback;
}

fn _int_opt(m: map, key: string, fallback: int = 0) -> int {
    if _has_opt(m, key) {
        try {
            return int(m[key]);
        } catch (_e) {
            return fallback;
        }
    }
    return fallback;
}

fn _float_opt(m: map, key: string, fallback: float = 0.0) -> float {
    if _has_opt(m, key) {
        try {
            return float(m[key]);
        } catch (_e) {
            return fallback;
        }
    }
    return fallback;
}

fn _looks_like_url(p: string) -> bool {
    return string(p).contains("://");
}

fn _validate_input_path(path: string, check_exists: bool) {
    let p = string(path).trim();
    if len(p) == 0 {
        return err("input path must not be empty");
    }
    if check_exists and not _looks_like_url(p) and not file_exists(p) {
        return err("input file not found: " + p);
    }
    return ok(p);
}

fn _is_raw_adts_aac(path: string) -> bool {
    let ext = path_ext(string(path)).trim().lower();
    return ext == "aac";
}

fn _resolve_target_container(out_path: string, container_override: string) {
    if len(container_override) > 0 {
        return formats.resolve_container(container_override);
    }
    return formats.container_for_path(out_path);
}

fn _apply_video_encoding(c, vopts: map, container_desc: map, stream_spec: string) {
    let codec_name = _str_opt(vopts, "codec", "");
    if len(codec_name) == 0 {
        codec_name = string(container_desc["default_vcodec"]);
    }
    if len(codec_name) == 0 {
        codec_name = "h264";
    }
    let cr = formats.resolve_video_codec(codec_name);
    if cr.is_err() {
        return cr;
    }
    let desc = cr.unwrap();
    let encoder = string(desc["encoder"]);
    let family = string(desc["family"]);

    if _bool_opt(vopts, "hardware", false) and (family == "h264" or family == "h265") {
        encoder = ffpresets.gpu_video_codec(ffcore.detect_os(), family);
    }

    if len(stream_spec) > 0 {
        c.raw_argv(list("-c:" + stream_spec, encoder));
    } else {
        c.video_codec(encoder);
    }

    if family == "copy" {
        return ok(true);
    }

    // Resolution: explicit width/height or preset string ("1080p", "1280x720")
    let w = _int_opt(vopts, "width", 0);
    let h = _int_opt(vopts, "height", 0);
    if _has_opt(vopts, "resolution") and w == 0 and h == 0 {
        let rr = formats.parse_resolution(string(vopts["resolution"]));
        if rr.is_err() {
            return rr;
        }
        let rm = rr.unwrap();
        w = int(rm["width"]);
        h = int(rm["height"]);
    }
    if w > 0 or h > 0 {
        let sw = if w > 0 { string(w) } else { "-2" };
        let sh = if h > 0 { string(h) } else { "-2" };
        c.raw_argv(list("-vf", "scale=" + sw + ":" + sh));
    }

    // Frame rate
    let fps_v = _float_opt(vopts, "fps", 0.0);
    if fps_v < 0.0 {
        return err("video fps must be positive, got " + string(fps_v));
    }
    if fps_v > 0.0 {
        c.fps(fps_v);
    }

    // Bitrate vs quality (CRF)
    let has_bitrate = _has_opt(vopts, "bitrate");
    if has_bitrate {
        let br = formats.normalize_bitrate(vopts["bitrate"]);
        if br.is_err() {
            return br;
        }
        let bs = string(br.unwrap());
        if len(bs) > 0 {
            if len(stream_spec) > 0 {
                c.raw_argv(list("-b:" + stream_spec, bs));
            } else {
                c.bitrate(bs);
            }
        }
    } elif bool(desc["supports_crf"]) {
        let crf_val = int(desc["default_crf"]);
        if _has_opt(vopts, "quality") {
            let qr = formats.quality_to_crf(vopts["quality"], family);
            if qr.is_err() {
                return qr;
            }
            crf_val = int(qr.unwrap());
        }
        if crf_val >= 0 {
            c.crf(crf_val);
            if family == "vp9" {
                c.raw_argv(list("-b:v", "0"));
            }
        }
    }

    // Speed/efficiency preset (software x264/x265)
    if bool(desc["supports_preset"]) and not _bool_opt(vopts, "hardware", false) {
        let preset_name = _str_opt(vopts, "preset", "");
        if len(preset_name) > 0 {
            c.preset(preset_name);
        }
    }

    // Pixel format (default yuv420p for h264/h265 playback compatibility)
    let pix = _str_opt(vopts, "pixel_format", "");
    if len(pix) == 0 and (family == "h264" or family == "h265") {
        pix = "yuv420p";
    }
    if len(pix) > 0 {
        c.pix_fmt(pix);
    }

    return ok(true);
}

fn _apply_audio_encoding(c, aopts: map, container_desc: map, stream_spec: string) {
    let codec_name = _str_opt(aopts, "codec", "");
    if len(codec_name) == 0 {
        codec_name = string(container_desc["default_acodec"]);
    }
    if len(codec_name) == 0 {
        codec_name = "aac";
    }
    let cr = formats.resolve_audio_codec(codec_name);
    if cr.is_err() {
        return cr;
    }
    let desc = cr.unwrap();
    let encoder = string(desc["encoder"]);
    let canonical = string(desc["name"]);

    if len(stream_spec) > 0 {
        c.raw_argv(list("-c:" + stream_spec, encoder));
    } else {
        c.audio_codec(encoder);
    }

    if canonical == "copy" {
        return ok(true);
    }

    // Bitrate (or quality-derived bitrate for lossy codecs)
    if not bool(desc["lossless"]) {
        let br_str = "";
        if _has_opt(aopts, "bitrate") {
            let br = formats.normalize_bitrate(aopts["bitrate"]);
            if br.is_err() {
                return br;
            }
            br_str = string(br.unwrap());
        } elif _has_opt(aopts, "quality") {
            br_str = formats.audio_quality_bitrate(aopts["quality"], canonical);
        } else {
            br_str = string(desc["default_bitrate"]);
        }
        if len(br_str) > 0 {
            if len(stream_spec) > 0 {
                c.raw_argv(list("-b:" + stream_spec, br_str));
            } else {
                c.audio_bitrate(br_str);
            }
        }
    }

    // Sample rate (Hz)
    let sr = _int_opt(aopts, "sample_rate", 0);
    if sr < 0 {
        return err("audio sample_rate must be positive, got " + string(sr));
    }
    if sr > 0 {
        c.sample_rate(sr);
    }

    // Channel count
    let ch = _int_opt(aopts, "channels", 0);
    if ch < 0 {
        return err("audio channels must be positive, got " + string(ch));
    }
    if ch > 0 {
        c.channels(ch);
    }

    return ok(true);
}

/// Build an FFmpeg argv execution plan for multi-track muxing.
///
/// `spec` map keys:
///   tracks:    list of maps { kind: "video"|"audio"|"subtitle", path, stream_index,
///                             codec, bitrate, quality, sample_rate, channels,
///                             fps, width, height, resolution, language, title, default }
///   output:    string output path
///   container: optional container override ("mp4", "mkv", "mov", ...)
///   faststart: bool (default true for mp4/mov)
///   shortest:  bool (default false)
///   metadata:  optional map of container-level tags
///   check_exists: bool (default true; false for dry-run/plan unit tests)
public fn build_mux_plan(spec: map) {
    if spec == null or type_of(spec) != "map" {
        return err("mux: specification must be a map");
    }
    let out_path = _str_opt(spec, "output", "");
    if len(out_path) == 0 {
        return err("mux: output path must not be empty");
    }
    let tracks = list();
    if _has_opt(spec, "tracks") and type_of(spec["tracks"]) == "list" {
        tracks = spec["tracks"];
    }
    if len(tracks) == 0 {
        return err("mux: at least one media track is required");
    }
    let check_exists = _bool_opt(spec, "check_exists", true);
    let container_override = _str_opt(spec, "container", "");
    let cr = _resolve_target_container(out_path, container_override);
    if cr.is_err() {
        return cr;
    }
    let cdesc = cr.unwrap();
    let cname = string(cdesc["name"]);

    let c = ffbuilder.cmd();

    // Register inputs in order
    let i = 0;
    while i < len(tracks) {
        let tr = tracks[i];
        if type_of(tr) != "map" {
            return err("mux: track " + string(i) + " must be a map");
        }
        let vp = _validate_input_path(_str_opt(tr, "path", ""), check_exists);
        if vp.is_err() {
            return err("mux: " + string(vp.unwrap_err()));
        }
        let kind = _str_opt(tr, "kind", "");
        if kind != "video" and kind != "audio" and kind != "subtitle" {
            return err("mux: unsupported track kind '" + kind + "'");
        }
        if kind == "video" and _has_opt(tr, "input_fps") {
            let ifps = _float_opt(tr, "input_fps", 0.0);
            if ifps > 0.0 {
                c.input_fps(ifps);
            }
        }
        c.input(string(vp.unwrap()));
        i += 1;
    }

    // Stream mappings, per-track codecs, bitstream filters, metadata
    let v_idx = 0;
    let a_idx = 0;
    let s_idx = 0;
    let ti = 0;
    while ti < len(tracks) {
        let tr = tracks[ti];
        let kind = _str_opt(tr, "kind", "");
        let path = _str_opt(tr, "path", "");
        let src_stream = _int_opt(tr, "stream_index", 0);

        if kind == "video" {
            c.map(string(ti) + ":v:" + string(src_stream));
            let sspec = "v:" + string(v_idx);
            let want_codec = _str_opt(tr, "codec", "copy");
            let tr_opts = map("codec", want_codec);
            if _has_opt(tr, "bitrate") { tr_opts.set("bitrate", tr["bitrate"]); }
            if _has_opt(tr, "quality") { tr_opts.set("quality", tr["quality"]); }
            if _has_opt(tr, "fps") { tr_opts.set("fps", tr["fps"]); }
            if _has_opt(tr, "width") { tr_opts.set("width", tr["width"]); }
            if _has_opt(tr, "height") { tr_opts.set("height", tr["height"]); }
            if _has_opt(tr, "resolution") { tr_opts.set("resolution", tr["resolution"]); }
            if _has_opt(tr, "preset") { tr_opts.set("preset", tr["preset"]); }
            if _has_opt(tr, "hardware") { tr_opts.set("hardware", tr["hardware"]); }
            let vr = _apply_video_encoding(c, tr_opts, cdesc, sspec);
            if vr.is_err() {
                return vr;
            }
            let lang = _str_opt(tr, "language", "");
            if len(lang) > 0 {
                c.raw_argv(list("-metadata:s:" + sspec, "language=" + lang));
            }
            let title = _str_opt(tr, "title", "");
            if len(title) > 0 {
                c.raw_argv(list("-metadata:s:" + sspec, "title=" + title));
            }
            v_idx += 1;
        } elif kind == "audio" {
            c.map(string(ti) + ":a:" + string(src_stream));
            let sspec = "a:" + string(a_idx);
            let want_codec = _str_opt(tr, "codec", "copy");
            let tr_opts = map("codec", want_codec);
            if _has_opt(tr, "bitrate") { tr_opts.set("bitrate", tr["bitrate"]); }
            if _has_opt(tr, "quality") { tr_opts.set("quality", tr["quality"]); }
            if _has_opt(tr, "sample_rate") { tr_opts.set("sample_rate", tr["sample_rate"]); }
            if _has_opt(tr, "channels") { tr_opts.set("channels", tr["channels"]); }
            let ar = _apply_audio_encoding(c, tr_opts, cdesc, sspec);
            if ar.is_err() {
                return ar;
            }
            // Raw ADTS .aac stream-copied into MP4/MOV/M4A needs aac_adtstoasc BSF.
            if want_codec == "copy" and _is_raw_adts_aac(path) and (cname == "mp4" or cname == "mov" or cname == "m4a") {
                c.raw_argv(list("-bsf:" + sspec, "aac_adtstoasc"));
            }
            let lang = _str_opt(tr, "language", "");
            if len(lang) > 0 {
                c.raw_argv(list("-metadata:s:" + sspec, "language=" + lang));
            }
            let title = _str_opt(tr, "title", "");
            if len(title) > 0 {
                c.raw_argv(list("-metadata:s:" + sspec, "title=" + title));
            }
            a_idx += 1;
        } else {
            c.map(string(ti) + ":s:" + string(src_stream));
            let sspec = "s:" + string(s_idx);
            let sub_codec = _str_opt(tr, "codec", "");
            if len(sub_codec) == 0 {
                sub_codec = if cname == "mp4" or cname == "mov" { "mov_text" } else { "copy" };
            }
            c.raw_argv(list("-c:" + sspec, sub_codec));
            let lang = _str_opt(tr, "language", "");
            if len(lang) > 0 {
                c.raw_argv(list("-metadata:s:" + sspec, "language=" + lang));
            }
            let title = _str_opt(tr, "title", "");
            if len(title) > 0 {
                c.raw_argv(list("-metadata:s:" + sspec, "title=" + title));
            }
            s_idx += 1;
        }
        ti += 1;
    }

    if _bool_opt(spec, "shortest", false) {
        c.shortest();
    }

    if _has_opt(spec, "metadata") and type_of(spec["metadata"]) == "map" {
        for (mk, mv) in spec["metadata"] {
            c.metadata(string(mk), string(mv));
        }
    }

    if bool(cdesc["supports_faststart"]) and _bool_opt(spec, "faststart", true) {
        c.movflags("+faststart");
    }

    if len(container_override) > 0 {
        c.format(string(cdesc["muxer"]));
    }

    c.output(out_path);
    return ok(map(
        "argv", c.build(),
        "output", out_path,
        "container", cname,
        "primary_input", _str_opt(tracks[0], "path", "")
    ));
}

/// Build an FFmpeg argv execution plan for audio/video encoding or conversion.
///
/// `spec` map keys:
///   input:      string input path
///   output:     string output path
///   container:  optional container override ("mp4", "mkv", "mp3", "wav", "flac", ...)
///   video:      optional map { codec, bitrate, quality, preset, fps, width, height, resolution, pixel_format, hardware }
///               or false / "none" to strip video
///   audio:      optional map { codec, bitrate, quality, sample_rate, channels }
///               or false / "none" to strip audio
///   start:      optional start timestamp (string or seconds)
///   duration:   optional clip duration (string or seconds)
///   faststart:  bool (default true for mp4/mov)
///   metadata:   optional map of output tags
///   check_exists: bool (default true)
public fn build_encode_plan(spec: map) {
    if spec == null or type_of(spec) != "map" {
        return err("encode: specification must be a map");
    }
    let check_exists = _bool_opt(spec, "check_exists", true);
    let vp = _validate_input_path(_str_opt(spec, "input", ""), check_exists);
    if vp.is_err() {
        return err("encode: " + string(vp.unwrap_err()));
    }
    let in_path = string(vp.unwrap());
    let out_path = _str_opt(spec, "output", "");
    if len(out_path) == 0 {
        return err("encode: output path must not be empty");
    }
    let container_override = _str_opt(spec, "container", "");
    let cr = _resolve_target_container(out_path, container_override);
    if cr.is_err() {
        return cr;
    }
    let cdesc = cr.unwrap();
    let cname = string(cdesc["name"]);
    let audio_only = bool(cdesc["audio_only"]);

    let c = ffbuilder.cmd();

    if _has_opt(spec, "start") {
        c.input_at(in_path, string(spec["start"]));
    } else {
        c.input(in_path);
    }

    if _has_opt(spec, "duration") {
        c.duration(string(spec["duration"]));
    }

    // Video configuration
    let strip_video = audio_only;
    let vopts = map();
    if _has_opt(spec, "video") {
        let raw_v = spec["video"];
        if raw_v == false or string(raw_v).lower() == "none" {
            strip_video = true;
        } elif type_of(raw_v) == "map" {
            vopts = raw_v;
        } else {
            return err("encode: 'video' option must be a map or false");
        }
    }

    if strip_video {
        c.no_video();
    } else {
        let vr = _apply_video_encoding(c, vopts, cdesc, "");
        if vr.is_err() {
            return vr;
        }
    }

    // Audio configuration
    let strip_audio = false;
    let aopts = map();
    if _has_opt(spec, "audio") {
        let raw_a = spec["audio"];
        if raw_a == false or string(raw_a).lower() == "none" {
            strip_audio = true;
        } elif type_of(raw_a) == "map" {
            aopts = raw_a;
        } else {
            return err("encode: 'audio' option must be a map or false");
        }
    }

    if strip_audio {
        c.no_audio();
    } else {
        let ar = _apply_audio_encoding(c, aopts, cdesc, "");
        if ar.is_err() {
            return ar;
        }
    }

    if _has_opt(spec, "metadata") and type_of(spec["metadata"]) == "map" {
        for (mk, mv) in spec["metadata"] {
            c.metadata(string(mk), string(mv));
        }
    }

    if bool(cdesc["supports_faststart"]) and _bool_opt(spec, "faststart", true) {
        c.movflags("+faststart");
    }

    if len(container_override) > 0 {
        c.format(string(cdesc["muxer"]));
    }

    c.output(out_path);
    return ok(map(
        "argv", c.build(),
        "output", out_path,
        "container", cname,
        "primary_input", in_path
    ));
}

/// Extract a concise, human-readable error summary from FFmpeg stderr/report text.
public fn extract_error_summary(stderr_text: string) -> string {
    let raw = string(stderr_text).replace("\r", "").trim();
    if len(raw) == 0 {
        return "media backend exited with a non-zero status";
    }
    let lines = raw.split("\n");
    let picked = list();
    let i = len(lines) - 1;
    while i >= 0 and len(picked) < 3 {
        let ln = string(lines[i]).trim();
        if len(ln) > 0 and not ln.starts_with("ffmpeg started on") and not ln.starts_with("Command line:") {
            picked.push(ln);
        }
        i -= 1;
    }
    if len(picked) == 0 {
        return raw;
    }
    let ordered = list();
    let j = len(picked) - 1;
    while j >= 0 {
        ordered.push(picked[j]);
        j -= 1;
    }
    return join(ordered, " | ");
}
