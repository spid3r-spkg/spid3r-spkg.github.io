// probe.mt — Structured media introspection built on the ffmpeg/probe backend.
//
// Converts raw ffprobe JSON payloads into typed MediaInfo, VideoStream,
// AudioStream, and SubtitleStream instances.

import "core" as ffcore;
import "probe" as ffprobe;
import { MediaInfo, VideoStream, AudioStream, SubtitleStream } from "media_types";

fn _str_field(m: map, key: string, fallback: string = "") -> string {
    if m.has(key) and m[key] != null {
        return string(m[key]);
    }
    return fallback;
}

fn _int_field(m: map, key: string, fallback: int = 0) -> int {
    if m.has(key) and m[key] != null {
        return ffcore.to_i(m[key]);
    }
    return fallback;
}

fn _float_field(m: map, key: string, fallback: float = -1.0) -> float {
    if m.has(key) and m[key] != null {
        return ffcore.to_f(m[key]);
    }
    return fallback;
}

fn _stream_tag(s: map, key: string) -> string {
    if s.has("tags") and type_of(s["tags"]) == "map" {
        let tg = s["tags"];
        if tg.has(key) and tg[key] != null {
            return string(tg[key]);
        }
    }
    return "";
}

fn _is_default_stream(s: map) -> bool {
    if s.has("disposition") and type_of(s["disposition"]) == "map" {
        let d = s["disposition"];
        if d.has("default") {
            return int(d["default"]) == 1;
        }
    }
    return false;
}

fn _is_attached_pic(s: map) -> bool {
    if s.has("disposition") and type_of(s["disposition"]) == "map" {
        let d = s["disposition"];
        if d.has("attached_pic") {
            return int(d["attached_pic"]) == 1;
        }
    }
    return false;
}

fn _parse_stream_fps(s: map) -> float {
    let rate = _str_field(s, "avg_frame_rate", "");
    if len(rate) == 0 or rate == "N/A" or rate == "0/0" {
        rate = _str_field(s, "r_frame_rate", "");
    }
    if len(rate) == 0 or rate == "N/A" or rate == "0/0" {
        return 0.0;
    }
    return ffcore.parse_fraction(rate);
}

/// Convert a raw ffprobe JSON map (with "format", "streams", optional "chapters")
/// into a strongly-structured MediaInfo instance. Exposed for unit testing as well.
public fn from_ffprobe_data(path: string, raw: map) -> MediaInfo {
    let fmt = map();
    if raw.has("format") and type_of(raw["format"]) == "map" {
        fmt = raw["format"];
    }
    let raw_streams = list();
    if raw.has("streams") and type_of(raw["streams"]) == "list" {
        raw_streams = raw["streams"];
    }
    let chapters = list();
    if raw.has("chapters") and type_of(raw["chapters"]) == "list" {
        chapters = raw["chapters"];
    }

    let duration = _float_field(fmt, "duration", -1.0);
    let bitrate = _int_field(fmt, "bit_rate", 0);
    let size_bytes = _int_field(fmt, "size", 0);
    let container = _str_field(fmt, "format_name", "");
    let tags = map();
    if fmt.has("tags") and type_of(fmt["tags"]) == "map" {
        tags = fmt["tags"];
    }

    let video_streams = list();
    let audio_streams = list();
    let subtitle_streams = list();

    for s in raw_streams {
        if type_of(s) != "map" {
            continue;
        }
        let kind = _str_field(s, "codec_type", "");
        let idx = _int_field(s, "index", 0);
        let codec = _str_field(s, "codec_name", "");
        let lang = _stream_tag(s, "language");
        let title = _stream_tag(s, "title");
        let is_def = _is_default_stream(s);

        if kind == "video" and not _is_attached_pic(s) {
            let sdur = _float_field(s, "duration", duration);
            if duration < 0.0 and sdur >= 0.0 {
                duration = sdur;
            }
            video_streams.push(new VideoStream(
                idx,
                codec,
                _str_field(s, "profile", ""),
                _int_field(s, "width", 0),
                _int_field(s, "height", 0),
                _parse_stream_fps(s),
                _int_field(s, "bit_rate", 0),
                _str_field(s, "pix_fmt", ""),
                sdur,
                lang,
                title,
                is_def
            ));
        } elif kind == "audio" {
            let sdur = _float_field(s, "duration", duration);
            if duration < 0.0 and sdur >= 0.0 {
                duration = sdur;
            }
            audio_streams.push(new AudioStream(
                idx,
                codec,
                _int_field(s, "sample_rate", 0),
                _int_field(s, "channels", 0),
                _str_field(s, "channel_layout", ""),
                _int_field(s, "bit_rate", 0),
                sdur,
                lang,
                title,
                is_def
            ));
        } elif kind == "subtitle" {
            subtitle_streams.push(new SubtitleStream(
                idx,
                codec,
                lang,
                title,
                is_def
            ));
        }
    }

    return new MediaInfo(
        path,
        container,
        duration,
        bitrate,
        size_bytes,
        video_streams,
        audio_streams,
        subtitle_streams,
        tags,
        chapters
    );
}

/// Probe a media file and return ok(MediaInfo) or err(string).
public fn probe_file(path: string) {
    let p = string(path).trim();
    if len(p) == 0 {
        return err("media.probe: path must not be empty");
    }
    let res = ffprobe.media_info(p);
    if res.is_err() {
        return err("media.probe: " + string(res.unwrap_err()));
    }
    return ok(from_ffprobe_data(p, res.unwrap()));
}
