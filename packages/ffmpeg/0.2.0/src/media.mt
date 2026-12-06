// lib.mt — Public entry point for the Spid3r Media Processing API (`media`).
//
// Provides a clean, idiomatic, high-level API for media probing, muxing,
// encoding, conversion, live progress tracking, and job cancellation backed
// by the `ffmpeg` package without exposing FFmpeg CLI flags.
//
// Usage:
//   import "ffmpeg/media" as media;
//
//   let info = media.probe("clip.mp4").unwrap();
//   media.mux("video.h264", "audio.aac", "out.mp4");
//   media.encode_audio("in.wav", "out.mp3", map("bitrate", "192k"));

import "media_types" as types;
import "media_formats" as formats;
import "media_probe" as probem;
import "media_job" as jobm;
import { CancelToken } from "media_job";
import "media_muxer" as muxerm;
import { MediaMuxer } from "media_muxer";
import "media_encoder" as encoderm;
import { MediaEncoder } from "media_encoder";
import "media_backend" as backend;

public const VERSION: string = "0.2.0";

// ---------------------------------------------------------------------------
// Backend discovery & configuration
// ---------------------------------------------------------------------------

public fn is_available() -> bool {
    return backend.is_available();
}

public fn check_backend() {
    return backend.check_backend();
}

public fn set_ffmpeg_path(path: string) -> bool {
    return backend.set_ffmpeg_path(path);
}

public fn set_ffprobe_path(path: string) -> bool {
    return backend.set_ffprobe_path(path);
}

// ---------------------------------------------------------------------------
// Format & codec discovery
// ---------------------------------------------------------------------------

public fn supported_video_codecs() -> list {
    return formats.supported_video_codecs();
}

public fn supported_audio_codecs() -> list {
    return formats.supported_audio_codecs();
}

public fn supported_containers() -> list {
    return formats.supported_containers();
}

// ---------------------------------------------------------------------------
// Media probing
// ---------------------------------------------------------------------------

public fn probe(path: string) {
    return probem.probe_file(path);
}

// ---------------------------------------------------------------------------
// Media muxing & remuxing
// ---------------------------------------------------------------------------

public fn muxer() -> MediaMuxer {
    return muxerm.muxer();
}

public fn mux(video_path: string, audio_path: string, out_path: string, opts = null) {
    return muxerm.mux(video_path, audio_path, out_path, opts);
}

public fn remux(in_path: string, out_path: string, opts = null) {
    return muxerm.remux(in_path, out_path, opts);
}

// ---------------------------------------------------------------------------
// Media encoding & conversion
// ---------------------------------------------------------------------------

public fn open(input_path: string) -> MediaEncoder {
    return encoderm.open(input_path);
}

public fn encoder(input_path: string) -> MediaEncoder {
    return encoderm.encoder(input_path);
}

public fn encode(in_path: string, out_path: string, opts = null) {
    return encoderm.encode(in_path, out_path, opts);
}

public fn encode_audio(in_path: string, out_path: string, opts = null) {
    return encoderm.encode_audio(in_path, out_path, opts);
}

public fn encode_video(in_path: string, out_path: string, opts = null) {
    return encoderm.encode_video(in_path, out_path, opts);
}

public fn convert(in_path: string, out_path: string, opts = null) {
    return encoderm.convert(in_path, out_path, opts);
}

public fn extract_audio(in_path: string, out_path: string, opts = null) {
    return encoderm.extract_audio(in_path, out_path, opts);
}

// ---------------------------------------------------------------------------
// Cancellation & formatting helpers
// ---------------------------------------------------------------------------

public fn cancel_token() -> CancelToken {
    return jobm.cancel_token();
}

public fn format_duration(sec: float) -> string {
    return types.format_duration(sec);
}
