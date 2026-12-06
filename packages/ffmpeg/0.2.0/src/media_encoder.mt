// encoder.mt — High-level audio/video encoding, conversion, and fluent pipeline API.
//
// Supports encoding audio (MP3, AAC, WAV, FLAC, Opus, OGG, ALAC) and video
// (H.264, H.265/HEVC, VP9, AV1, ProRes) with configurable bitrate, sample rate,
// channels, frame rate, resolution, quality, live progress, and cancellation.

import "media_backend" as backend;
import "media_job" as job;

/// Fluent media encoder / transcoder bound to a single input file or URL.
///
/// Example:
///   media.open("raw.mov")
///       .video_codec("h265")
///       .resolution("1080p")
///       .fps(30.0)
///       .quality("high")
///       .audio_codec("aac")
///       .audio_bitrate("192k")
///       .sample_rate(48000)
///       .on_progress(fn(p) { println(p.format()); })
///       .save("out.mp4");
public class MediaEncoder {
    let input_path: string;
    let container_name: string;
    let video_opts: map;
    let audio_opts: map;
    let strip_video: bool;
    let strip_audio: bool;
    let start_pos: string;
    let clip_duration: string;
    let faststart_flag: bool;
    let overwrite_flag: bool;
    let meta_tags: map;
    let progress_cb: any;
    let token: any;

    fn new(input_path: string) {
        self.input_path = string(input_path);
        self.container_name = "";
        self.video_opts = map();
        self.audio_opts = map();
        self.strip_video = false;
        self.strip_audio = false;
        self.start_pos = "";
        self.clip_duration = "";
        self.faststart_flag = true;
        self.overwrite_flag = true;
        self.meta_tags = map();
        self.progress_cb = null;
        self.token = null;
    }

    /// Merge a map of video options ({ codec, bitrate, quality, preset, fps,
    /// resolution, width, height, pixel_format, hardware }) or pass false to strip video.
    public fn video(self, opts) {
        if opts == false {
            self.strip_video = true;
            return self;
        }
        if opts != null and type_of(opts) == "map" {
            self.strip_video = false;
            for (k, v) in opts {
                self.video_opts.set(string(k), v);
            }
        }
        return self;
    }

    /// Merge a map of audio options ({ codec, bitrate, quality, sample_rate,
    /// channels }) or pass false to strip audio.
    public fn audio(self, opts) {
        if opts == false {
            self.strip_audio = true;
            return self;
        }
        if opts != null and type_of(opts) == "map" {
            self.strip_audio = false;
            for (k, v) in opts {
                self.audio_opts.set(string(k), v);
            }
        }
        return self;
    }

    /// Strip all video streams (audio-only output).
    public fn no_video(self) {
        self.strip_video = true;
        return self;
    }

    /// Strip all audio streams (video-only output).
    public fn no_audio(self) {
        self.strip_audio = true;
        return self;
    }

    /// Set video codec ("h264", "h265", "vp9", "av1", "copy", ...).
    public fn video_codec(self, codec: string) {
        self.strip_video = false;
        self.video_opts.set("codec", string(codec));
        return self;
    }

    /// Set video target bitrate (e.g. "4M", "2500k", or bits/sec int).
    public fn video_bitrate(self, bitrate) {
        self.video_opts.set("bitrate", bitrate);
        return self;
    }

    /// Set encoding quality ("low"|"medium"|"high"|"very_high"|"lossless" or 0..100).
    /// Applies to video quality (and audio quality when audio-only or no explicit audio bitrate).
    public fn quality(self, q) {
        self.video_opts.set("quality", q);
        if not self.audio_opts.has("quality") {
            self.audio_opts.set("quality", q);
        }
        return self;
    }

    /// Set software encoder speed preset ("ultrafast".."veryslow").
    public fn preset(self, name: string) {
        self.video_opts.set("preset", string(name));
        return self;
    }

    /// Enable/disable hardware acceleration for H.264/H.265 encoding.
    public fn hardware(self, enabled: bool) {
        self.video_opts.set("hardware", bool(enabled));
        return self;
    }

    /// Set output video resolution using a preset ("720p", "1080p", "4k", "1280x720").
    public fn resolution(self, spec: string) {
        self.video_opts.set("resolution", string(spec));
        return self;
    }

    /// Set explicit output video dimensions (pass 0 for either axis to preserve aspect ratio).
    public fn size(self, width: int, height: int) {
        self.video_opts.set("width", int(width));
        self.video_opts.set("height", int(height));
        return self;
    }

    /// Set output video frame rate (fps).
    public fn fps(self, rate: float) {
        self.video_opts.set("fps", float(rate));
        return self;
    }

    /// Set audio codec ("aac", "mp3", "wav", "flac", "opus", "ogg", "copy", ...).
    public fn audio_codec(self, codec: string) {
        self.strip_audio = false;
        self.audio_opts.set("codec", string(codec));
        return self;
    }

    /// Set audio bitrate (e.g. "128k", "192k", "320k", or bits/sec int).
    public fn audio_bitrate(self, bitrate) {
        self.audio_opts.set("bitrate", bitrate);
        return self;
    }

    /// Set audio sample rate in Hz (e.g. 44100, 48000).
    public fn sample_rate(self, hz: int) {
        self.audio_opts.set("sample_rate", int(hz));
        return self;
    }

    /// Set audio channel count (1 = mono, 2 = stereo, 6 = 5.1).
    public fn channels(self, count: int) {
        self.audio_opts.set("channels", int(count));
        return self;
    }

    /// Explicitly select output container format ("mp4", "mkv", "mp3", "wav", "flac", ...).
    public fn container(self, format_name: string) {
        self.container_name = string(format_name);
        return self;
    }

    /// Seek to a start timestamp (e.g. "00:00:10" or "10.5").
    public fn start_at(self, ts) {
        self.start_pos = string(ts);
        return self;
    }

    /// Limit output clip length (e.g. "30" or "00:00:30").
    public fn trim_duration(self, dur) {
        self.clip_duration = string(dur);
        return self;
    }

    /// Enable/disable MP4/MOV faststart moov atom placement (default true).
    public fn faststart(self, enabled: bool) {
        self.faststart_flag = bool(enabled);
        return self;
    }

    /// Overwrite existing output file (default true).
    public fn overwrite(self, enabled: bool) {
        self.overwrite_flag = bool(enabled);
        return self;
    }

    /// Attach a metadata tag to the output file.
    public fn tag(self, key: string, value: string) {
        self.meta_tags.set(string(key), string(value));
        return self;
    }

    /// Register a live progress callback: fn(ev: ProgressEvent).
    public fn on_progress(self, cb) {
        self.progress_cb = cb;
        return self;
    }

    /// Attach a cooperative CancelToken for mid-encode cancellation.
    public fn with_cancel(self, cancel_tok) {
        self.token = cancel_tok;
        return self;
    }

    fn _build_spec(self, out_path: string, check_exists: bool) -> map {
        let spec = map(
            "input", self.input_path,
            "output", string(out_path),
            "container", self.container_name,
            "faststart", self.faststart_flag,
            "metadata", self.meta_tags,
            "check_exists", check_exists
        );
        if self.strip_video {
            spec.set("video", false);
        } else {
            spec.set("video", self.video_opts);
        }
        if self.strip_audio {
            spec.set("audio", false);
        } else {
            spec.set("audio", self.audio_opts);
        }
        if len(self.start_pos) > 0 {
            spec.set("start", self.start_pos);
        }
        if len(self.clip_duration) > 0 {
            spec.set("duration", self.clip_duration);
        }
        return spec;
    }

    fn _exec_opts(self) -> map {
        return map(
            "overwrite", self.overwrite_flag,
            "on_progress", self.progress_cb,
            "cancel_token", self.token
        );
    }

    /// Inspect the resolved backend plan without running FFmpeg (dry-run / tests).
    public fn plan(self, out_path: string, check_exists: bool = false) {
        return backend.build_encode_plan(self._build_spec(out_path, check_exists));
    }

    /// Execute the encode synchronously and return Result<MediaResult, string>.
    public fn save(self, out_path: string) {
        let pr = backend.build_encode_plan(self._build_spec(out_path, true));
        if pr.is_err() {
            return pr;
        }
        return job.execute_plan(pr.unwrap(), self._exec_opts());
    }

    /// Start the encode asynchronously and return Result<MediaJob, string>.
    public fn start(self, out_path: string) {
        let pr = backend.build_encode_plan(self._build_spec(out_path, true));
        if pr.is_err() {
            return pr;
        }
        return job.start_plan(pr.unwrap(), self._exec_opts());
    }
}

/// Create a fluent MediaEncoder for `input_path`.
public fn encoder(input_path: string) -> MediaEncoder {
    return new MediaEncoder(input_path);
}

/// Idiomatic alias for opening an input file into a fluent MediaEncoder pipeline.
public fn open(input_path: string) -> MediaEncoder {
    return new MediaEncoder(input_path);
}

fn _configure_encoder_from_opts(enc: MediaEncoder, opts) {
    if opts == null or type_of(opts) != "map" {
        return;
    }
    if opts.has("container") and opts["container"] != null {
        enc.container(string(opts["container"]));
    }
    if opts.has("video") and opts["video"] != null {
        enc.video(opts["video"]);
    }
    if opts.has("audio") and opts["audio"] != null {
        enc.audio(opts["audio"]);
    }
    if opts.has("video_codec") and opts["video_codec"] != null {
        enc.video_codec(string(opts["video_codec"]));
    }
    if opts.has("video_bitrate") and opts["video_bitrate"] != null {
        enc.video_bitrate(opts["video_bitrate"]);
    }
    if opts.has("audio_codec") and opts["audio_codec"] != null {
        enc.audio_codec(string(opts["audio_codec"]));
    }
    if opts.has("audio_bitrate") and opts["audio_bitrate"] != null {
        enc.audio_bitrate(opts["audio_bitrate"]);
    }
    if opts.has("quality") and opts["quality"] != null {
        enc.quality(opts["quality"]);
    }
    if opts.has("preset") and opts["preset"] != null {
        enc.preset(string(opts["preset"]));
    }
    if opts.has("hardware") and opts["hardware"] != null {
        enc.hardware(bool(opts["hardware"]));
    }
    if opts.has("resolution") and opts["resolution"] != null {
        enc.resolution(string(opts["resolution"]));
    }
    if opts.has("width") or opts.has("height") {
        let w = if opts.has("width") and opts["width"] != null { int(opts["width"]) } else { 0 };
        let h = if opts.has("height") and opts["height"] != null { int(opts["height"]) } else { 0 };
        enc.size(w, h);
    }
    if opts.has("fps") and opts["fps"] != null {
        enc.fps(float(opts["fps"]));
    }
    if opts.has("sample_rate") and opts["sample_rate"] != null {
        enc.sample_rate(int(opts["sample_rate"]));
    }
    if opts.has("channels") and opts["channels"] != null {
        enc.channels(int(opts["channels"]));
    }
    if opts.has("start") and opts["start"] != null {
        enc.start_at(opts["start"]);
    }
    if opts.has("duration") and opts["duration"] != null {
        enc.trim_duration(opts["duration"]);
    }
    if opts.has("faststart") and opts["faststart"] != null {
        enc.faststart(bool(opts["faststart"]));
    }
    if opts.has("overwrite") and opts["overwrite"] != null {
        enc.overwrite(bool(opts["overwrite"]));
    }
    if opts.has("on_progress") and opts["on_progress"] != null {
        enc.on_progress(opts["on_progress"]);
    }
    if opts.has("cancel_token") and opts["cancel_token"] != null {
        enc.with_cancel(opts["cancel_token"]);
    }
}

/// One-call general media encode / transcode.
public fn encode(in_path: string, out_path: string, opts = null) {
    let enc = encoder(in_path);
    _configure_encoder_from_opts(enc, opts);
    return enc.save(out_path);
}

/// One-call audio encoding (MP3, AAC, WAV, FLAC, Opus, OGG, ALAC).
/// Accepts audio-friendly keys directly: codec, bitrate, quality, sample_rate,
/// channels, container, on_progress, cancel_token.
public fn encode_audio(in_path: string, out_path: string, opts = null) {
    let enc = encoder(in_path).no_video();
    if opts != null and type_of(opts) == "map" {
        if opts.has("codec") and opts["codec"] != null {
            enc.audio_codec(string(opts["codec"]));
        }
        if opts.has("bitrate") and opts["bitrate"] != null {
            enc.audio_bitrate(opts["bitrate"]);
        }
    }
    _configure_encoder_from_opts(enc, opts);
    return enc.save(out_path);
}

/// One-call video encoding (H.264, H.265/HEVC, VP9, AV1, ProRes).
/// Accepts video-friendly keys directly: codec, bitrate, quality, preset, fps,
/// resolution, width, height, hardware, audio_codec, audio_bitrate, sample_rate,
/// channels, on_progress, cancel_token.
public fn encode_video(in_path: string, out_path: string, opts = null) {
    let enc = encoder(in_path);
    if opts != null and type_of(opts) == "map" {
        if opts.has("codec") and opts["codec"] != null {
            enc.video_codec(string(opts["codec"]));
        }
        if opts.has("bitrate") and opts["bitrate"] != null {
            enc.video_bitrate(opts["bitrate"]);
        }
    }
    _configure_encoder_from_opts(enc, opts);
    return enc.save(out_path);
}

/// Alias for general format conversion (inferred from output extension or `container`).
public fn convert(in_path: string, out_path: string, opts = null) {
    return encode(in_path, out_path, opts);
}

/// Extract audio track from any video/media file into an audio format.
public fn extract_audio(in_path: string, out_path: string, opts = null) {
    return encode_audio(in_path, out_path, opts);
}
