// types.mt — Domain models for the Spid3r Media Processing API.
//
// Exposes strongly-structured Spid3r classes for streams, media metadata,
// live progress events, and job results so callers never manipulate raw
// ffprobe JSON maps or FFmpeg CLI flags.

/// Metadata for a single video stream inside a media container.
public class VideoStream {
    public let index: int;
    public let codec: string;
    public let profile: string;
    public let width: int;
    public let height: int;
    public let fps: float;
    public let bitrate: int;
    public let pixel_format: string;
    public let duration: float;
    public let language: string;
    public let title: string;
    public let is_default: bool;

    fn new(
        index: int,
        codec: string,
        profile: string,
        width: int,
        height: int,
        fps: float,
        bitrate: int,
        pixel_format: string,
        duration: float,
        language: string,
        title: string,
        is_default: bool
    ) {
        self.index = index;
        self.codec = codec;
        self.profile = profile;
        self.width = width;
        self.height = height;
        self.fps = fps;
        self.bitrate = bitrate;
        self.pixel_format = pixel_format;
        self.duration = duration;
        self.language = language;
        self.title = title;
        self.is_default = is_default;
    }

    public fn resolution(self) -> string {
        if self.width > 0 and self.height > 0 {
            return string(self.width) + "x" + string(self.height);
        }
        return "unknown";
    }

    public fn to_map(self) -> map {
        return map(
            "index", self.index,
            "codec", self.codec,
            "profile", self.profile,
            "width", self.width,
            "height", self.height,
            "fps", self.fps,
            "bitrate", self.bitrate,
            "pixel_format", self.pixel_format,
            "duration", self.duration,
            "language", self.language,
            "title", self.title,
            "is_default", self.is_default
        );
    }
}

/// Metadata for a single audio stream inside a media container.
public class AudioStream {
    public let index: int;
    public let codec: string;
    public let sample_rate: int;
    public let channels: int;
    public let channel_layout: string;
    public let bitrate: int;
    public let duration: float;
    public let language: string;
    public let title: string;
    public let is_default: bool;

    fn new(
        index: int,
        codec: string,
        sample_rate: int,
        channels: int,
        channel_layout: string,
        bitrate: int,
        duration: float,
        language: string,
        title: string,
        is_default: bool
    ) {
        self.index = index;
        self.codec = codec;
        self.sample_rate = sample_rate;
        self.channels = channels;
        self.channel_layout = channel_layout;
        self.bitrate = bitrate;
        self.duration = duration;
        self.language = language;
        self.title = title;
        self.is_default = is_default;
    }

    public fn to_map(self) -> map {
        return map(
            "index", self.index,
            "codec", self.codec,
            "sample_rate", self.sample_rate,
            "channels", self.channels,
            "channel_layout", self.channel_layout,
            "bitrate", self.bitrate,
            "duration", self.duration,
            "language", self.language,
            "title", self.title,
            "is_default", self.is_default
        );
    }
}

/// Metadata for a single subtitle stream inside a media container.
public class SubtitleStream {
    public let index: int;
    public let codec: string;
    public let language: string;
    public let title: string;
    public let is_default: bool;

    fn new(index: int, codec: string, language: string, title: string, is_default: bool) {
        self.index = index;
        self.codec = codec;
        self.language = language;
        self.title = title;
        self.is_default = is_default;
    }

    public fn to_map(self) -> map {
        return map(
            "index", self.index,
            "codec", self.codec,
            "language", self.language,
            "title", self.title,
            "is_default", self.is_default
        );
    }
}

/// Complete, normalized metadata for a probed media file.
public class MediaInfo {
    public let path: string;
    public let container: string;
    public let duration: float;
    public let bitrate: int;
    public let size_bytes: int;
    public let has_video: bool;
    public let has_audio: bool;
    public let video: any;
    public let audio: any;
    public let video_streams: list;
    public let audio_streams: list;
    public let subtitle_streams: list;
    public let tags: map;
    public let chapters: list;

    fn new(
        path: string,
        container: string,
        duration: float,
        bitrate: int,
        size_bytes: int,
        video_streams: list,
        audio_streams: list,
        subtitle_streams: list,
        tags: map,
        chapters: list
    ) {
        self.path = path;
        self.container = container;
        self.duration = duration;
        self.bitrate = bitrate;
        self.size_bytes = size_bytes;
        self.video_streams = video_streams;
        self.audio_streams = audio_streams;
        self.subtitle_streams = subtitle_streams;
        self.has_video = len(video_streams) > 0;
        self.has_audio = len(audio_streams) > 0;
        self.video = if len(video_streams) > 0 { video_streams[0] } else { null };
        self.audio = if len(audio_streams) > 0 { audio_streams[0] } else { null };
        self.tags = tags;
        self.chapters = chapters;
    }

    public fn width(self) -> int {
        if self.video != null {
            return int(self.video.width);
        }
        return 0;
    }

    public fn height(self) -> int {
        if self.video != null {
            return int(self.video.height);
        }
        return 0;
    }

    public fn fps(self) -> float {
        if self.video != null {
            return float(self.video.fps);
        }
        return 0.0;
    }

    public fn video_codec(self) -> string {
        if self.video != null {
            return string(self.video.codec);
        }
        return "";
    }

    public fn audio_codec(self) -> string {
        if self.audio != null {
            return string(self.audio.codec);
        }
        return "";
    }

    public fn sample_rate(self) -> int {
        if self.audio != null {
            return int(self.audio.sample_rate);
        }
        return 0;
    }

    public fn channels(self) -> int {
        if self.audio != null {
            return int(self.audio.channels);
        }
        return 0;
    }

    public fn summary(self) -> string {
        let parts = list();
        if len(self.container) > 0 {
            parts.push(self.container);
        }
        if self.duration >= 0.0 {
            parts.push(format_duration(self.duration));
        }
        if self.has_video {
            let vpart = self.video_codec();
            if self.width() > 0 and self.height() > 0 {
                vpart = vpart + " " + string(self.width()) + "x" + string(self.height());
            }
            if self.fps() > 0.0 {
                vpart = vpart + " @" + format_fixed(self.fps(), 2) + "fps";
            }
            parts.push("video[" + vpart + "]");
        }
        if self.has_audio {
            let apart = self.audio_codec();
            if self.sample_rate() > 0 {
                apart = apart + " " + string(self.sample_rate()) + "Hz";
            }
            if self.channels() > 0 {
                apart = apart + " " + string(self.channels()) + "ch";
            }
            parts.push("audio[" + apart + "]");
        }
        if self.bitrate > 0 {
            parts.push(string(int(self.bitrate / 1000)) + "kbps");
        }
        return join(parts, " | ");
    }

    public fn to_map(self) -> map {
        let vs = list();
        for v in self.video_streams {
            vs.push(v.to_map());
        }
        let aus = list();
        for a in self.audio_streams {
            aus.push(a.to_map());
        }
        let subs = list();
        for s in self.subtitle_streams {
            subs.push(s.to_map());
        }
        return map(
            "path", self.path,
            "container", self.container,
            "duration", self.duration,
            "bitrate", self.bitrate,
            "size_bytes", self.size_bytes,
            "has_video", self.has_video,
            "has_audio", self.has_audio,
            "width", self.width(),
            "height", self.height(),
            "fps", self.fps(),
            "video_codec", self.video_codec(),
            "audio_codec", self.audio_codec(),
            "sample_rate", self.sample_rate(),
            "channels", self.channels(),
            "video_streams", vs,
            "audio_streams", aus,
            "subtitle_streams", subs,
            "tags", self.tags,
            "chapters", self.chapters
        );
    }
}

/// Snapshot of live or final progress during a media job.
public class ProgressEvent {
    public let percent: int;
    public let time_sec: float;
    public let total_sec: float;
    public let fps: float;
    public let speed: float;
    public let eta_sec: float;
    public let frame: int;
    public let size_bytes: int;
    public let bitrate_kbps: float;
    public let finished: bool;

    fn new(
        percent: int,
        time_sec: float,
        total_sec: float,
        fps: float,
        speed: float,
        eta_sec: float,
        frame: int,
        size_bytes: int,
        bitrate_kbps: float,
        finished: bool
    ) {
        self.percent = percent;
        self.time_sec = time_sec;
        self.total_sec = total_sec;
        self.fps = fps;
        self.speed = speed;
        self.eta_sec = eta_sec;
        self.frame = frame;
        self.size_bytes = size_bytes;
        self.bitrate_kbps = bitrate_kbps;
        self.finished = finished;
    }

    public fn format(self) -> string {
        let out = if self.percent >= 0 {
            string(self.percent) + "%"
        } else {
            "--"
        };
        out = out + " | " + format_duration(self.time_sec);
        if self.total_sec > 0.0 {
            out = out + " / " + format_duration(self.total_sec);
        }
        if self.speed > 0.0 {
            out = out + " | " + format_fixed(self.speed, 2) + "x";
        }
        if self.fps > 0.0 {
            out = out + " | " + format_fixed(self.fps, 1) + " fps";
        }
        if self.eta_sec >= 0.0 {
            out = out + " | eta " + format_duration(self.eta_sec);
        }
        return out;
    }

    public fn to_map(self) -> map {
        return map(
            "percent", self.percent,
            "time_sec", self.time_sec,
            "total_sec", self.total_sec,
            "fps", self.fps,
            "speed", self.speed,
            "eta_sec", self.eta_sec,
            "frame", self.frame,
            "size_bytes", self.size_bytes,
            "bitrate_kbps", self.bitrate_kbps,
            "finished", self.finished
        );
    }
}

/// Terminal outcome of a completed, cancelled, or failed media operation.
public class MediaResult {
    public let ok: bool;
    public let status: string;
    public let output: string;
    public let exit_code: int;
    public let duration_ms: int;
    public let error: string;
    public let progress: any;

    fn new(
        ok_flag: bool,
        status: string,
        output: string,
        exit_code: int,
        duration_ms: int,
        error: string,
        progress
    ) {
        self.ok = ok_flag;
        self.status = status;
        self.output = output;
        self.exit_code = exit_code;
        self.duration_ms = duration_ms;
        self.error = error;
        self.progress = progress;
    }

    public fn is_ok(self) -> bool {
        return self.ok and self.status == "completed";
    }

    public fn is_cancelled(self) -> bool {
        return self.status == "cancelled";
    }

    public fn is_failed(self) -> bool {
        return self.status == "failed";
    }

    public fn to_map(self) -> map {
        let pm = null;
        if self.progress != null {
            pm = self.progress.to_map();
        }
        return map(
            "ok", self.ok,
            "status", self.status,
            "output", self.output,
            "exit_code", self.exit_code,
            "duration_ms", self.duration_ms,
            "error", self.error,
            "progress", pm
        );
    }
}

// ---------------------------------------------------------------------------
// Formatting utilities
// ---------------------------------------------------------------------------

public fn format_fixed(v: float, places: int = 2) -> string {
    let f = float(v);
    if f < 0.0 {
        return "-" + format_fixed(0.0 - f, places);
    }
    let mult = 1;
    let i = 0;
    while i < places {
        mult = mult * 10;
        i += 1;
    }
    let scaled = int(f * float(mult) + 0.5);
    let whole = int(scaled / mult);
    let frac = scaled - whole * mult;
    let frac_s = string(frac);
    while len(frac_s) < places {
        frac_s = "0" + frac_s;
    }
    if places <= 0 {
        return string(whole);
    }
    return string(whole) + "." + frac_s;
}

public fn format_duration(sec: float) -> string {
    if sec < 0.0 {
        return "--:--:--";
    }
    let total = int(sec + 0.5);
    let h = int(total / 3600);
    let m = int((total - h * 3600) / 60);
    let s = total - h * 3600 - m * 60;
    let hs = if h < 10 { "0" + string(h) } else { string(h) };
    let ms = if m < 10 { "0" + string(m) } else { string(m) };
    let ss = if s < 10 { "0" + string(s) } else { string(s) };
    return hs + ":" + ms + ":" + ss;
}

public fn empty_progress(total_sec: float = 0.0) -> ProgressEvent {
    return new ProgressEvent(-1, 0.0, total_sec, 0.0, 0.0, -1.0, 0, 0, 0.0, false);
}
