// formats.mt — High-level codec, container, quality, and resolution registries.
//
// Translates developer-friendly media names ("h264", "h265", "mp3", "aac",
// "wav", "flac", "mp4", "mkv", "1080p", "high") into normalized descriptors
// consumed solely by the backend adapter.

/// Return the canonical list of supported high-level video codec names.
public fn supported_video_codecs() -> list {
    return list("h264", "h265", "hevc", "vp9", "vp8", "av1", "mpeg4", "prores", "copy");
}

/// Return the canonical list of supported high-level audio codec names.
public fn supported_audio_codecs() -> list {
    return list("aac", "mp3", "wav", "pcm", "pcm24", "flac", "opus", "ogg", "vorbis", "alac", "ac3", "copy");
}

/// Return the canonical list of supported container format names.
public fn supported_containers() -> list {
    return list("mp4", "mkv", "mov", "webm", "ts", "avi", "flv", "m4a", "mp3", "wav", "flac", "ogg", "opus", "aac");
}

/// Resolve a friendly video codec name into a backend descriptor map:
///   { name, encoder, family, lossless_crf, default_crf, supports_crf, supports_preset }
public fn resolve_video_codec(name: string) {
    let k = string(name).trim().lower();
    if k == "copy" or k == "passthrough" {
        return ok(map("name", "copy", "encoder", "copy", "family", "copy",
                      "default_crf", -1, "supports_crf", false, "supports_preset", false));
    }
    if k == "h264" or k == "avc" or k == "x264" or k == "libx264" {
        return ok(map("name", "h264", "encoder", "libx264", "family", "h264",
                      "default_crf", 22, "supports_crf", true, "supports_preset", true));
    }
    if k == "h265" or k == "hevc" or k == "x265" or k == "libx265" {
        return ok(map("name", "h265", "encoder", "libx265", "family", "h265",
                      "default_crf", 26, "supports_crf", true, "supports_preset", true));
    }
    if k == "vp9" or k == "libvpx-vp9" {
        return ok(map("name", "vp9", "encoder", "libvpx-vp9", "family", "vp9",
                      "default_crf", 30, "supports_crf", true, "supports_preset", false));
    }
    if k == "vp8" or k == "libvpx" {
        return ok(map("name", "vp8", "encoder", "libvpx", "family", "vp8",
                      "default_crf", 10, "supports_crf", true, "supports_preset", false));
    }
    if k == "av1" or k == "libaom-av1" or k == "svtav1" {
        return ok(map("name", "av1", "encoder", "libaom-av1", "family", "av1",
                      "default_crf", 32, "supports_crf", true, "supports_preset", false));
    }
    if k == "mpeg4" or k == "mp4v" {
        return ok(map("name", "mpeg4", "encoder", "mpeg4", "family", "mpeg4",
                      "default_crf", -1, "supports_crf", false, "supports_preset", false));
    }
    if k == "prores" or k == "prores_ks" {
        return ok(map("name", "prores", "encoder", "prores_ks", "family", "prores",
                      "default_crf", -1, "supports_crf", false, "supports_preset", false));
    }
    return err("unsupported video codec '" + string(name) + "' (supported: " + join(supported_video_codecs(), ", ") + ")");
}

/// Resolve a friendly audio codec name into a backend descriptor map:
///   { name, encoder, lossless, default_bitrate }
public fn resolve_audio_codec(name: string) {
    let k = string(name).trim().lower();
    if k == "copy" or k == "passthrough" {
        return ok(map("name", "copy", "encoder", "copy", "lossless", false, "default_bitrate", ""));
    }
    if k == "aac" or k == "m4a" {
        return ok(map("name", "aac", "encoder", "aac", "lossless", false, "default_bitrate", "192k"));
    }
    if k == "mp3" or k == "libmp3lame" {
        return ok(map("name", "mp3", "encoder", "libmp3lame", "lossless", false, "default_bitrate", "192k"));
    }
    if k == "wav" or k == "pcm" or k == "pcm16" or k == "pcm_s16le" {
        return ok(map("name", "wav", "encoder", "pcm_s16le", "lossless", true, "default_bitrate", ""));
    }
    if k == "pcm24" or k == "pcm_s24le" {
        return ok(map("name", "pcm24", "encoder", "pcm_s24le", "lossless", true, "default_bitrate", ""));
    }
    if k == "flac" {
        return ok(map("name", "flac", "encoder", "flac", "lossless", true, "default_bitrate", ""));
    }
    if k == "opus" or k == "libopus" {
        return ok(map("name", "opus", "encoder", "libopus", "lossless", false, "default_bitrate", "128k"));
    }
    if k == "ogg" or k == "vorbis" or k == "libvorbis" {
        return ok(map("name", "vorbis", "encoder", "libvorbis", "lossless", false, "default_bitrate", "160k"));
    }
    if k == "alac" {
        return ok(map("name", "alac", "encoder", "alac", "lossless", true, "default_bitrate", ""));
    }
    if k == "ac3" {
        return ok(map("name", "ac3", "encoder", "ac3", "lossless", false, "default_bitrate", "384k"));
    }
    return err("unsupported audio codec '" + string(name) + "' (supported: " + join(supported_audio_codecs(), ", ") + ")");
}

/// Resolve a container format name (or extension without leading dot) into:
///   { name, muxer, audio_only, supports_faststart, default_vcodec, default_acodec }
public fn resolve_container(name: string) {
    let k = string(name).trim().lower();
    if k.starts_with(".") {
        k = k.slice(1, len(k));
    }
    if k == "mp4" or k == "m4v" {
        return ok(map("name", "mp4", "muxer", "mp4", "audio_only", false,
                      "supports_faststart", true, "default_vcodec", "h264", "default_acodec", "aac"));
    }
    if k == "mkv" or k == "matroska" {
        return ok(map("name", "mkv", "muxer", "matroska", "audio_only", false,
                      "supports_faststart", false, "default_vcodec", "h264", "default_acodec", "aac"));
    }
    if k == "mov" {
        return ok(map("name", "mov", "muxer", "mov", "audio_only", false,
                      "supports_faststart", true, "default_vcodec", "h264", "default_acodec", "aac"));
    }
    if k == "webm" {
        return ok(map("name", "webm", "muxer", "webm", "audio_only", false,
                      "supports_faststart", false, "default_vcodec", "vp9", "default_acodec", "opus"));
    }
    if k == "ts" or k == "mpegts" or k == "m2ts" {
        return ok(map("name", "ts", "muxer", "mpegts", "audio_only", false,
                      "supports_faststart", false, "default_vcodec", "h264", "default_acodec", "aac"));
    }
    if k == "avi" {
        return ok(map("name", "avi", "muxer", "avi", "audio_only", false,
                      "supports_faststart", false, "default_vcodec", "mpeg4", "default_acodec", "mp3"));
    }
    if k == "flv" {
        return ok(map("name", "flv", "muxer", "flv", "audio_only", false,
                      "supports_faststart", false, "default_vcodec", "h264", "default_acodec", "aac"));
    }
    if k == "m4a" {
        return ok(map("name", "m4a", "muxer", "ipod", "audio_only", true,
                      "supports_faststart", true, "default_vcodec", "", "default_acodec", "aac"));
    }
    if k == "mp3" {
        return ok(map("name", "mp3", "muxer", "mp3", "audio_only", true,
                      "supports_faststart", false, "default_vcodec", "", "default_acodec", "mp3"));
    }
    if k == "wav" {
        return ok(map("name", "wav", "muxer", "wav", "audio_only", true,
                      "supports_faststart", false, "default_vcodec", "", "default_acodec", "wav"));
    }
    if k == "flac" {
        return ok(map("name", "flac", "muxer", "flac", "audio_only", true,
                      "supports_faststart", false, "default_vcodec", "", "default_acodec", "flac"));
    }
    if k == "ogg" {
        return ok(map("name", "ogg", "muxer", "ogg", "audio_only", true,
                      "supports_faststart", false, "default_vcodec", "", "default_acodec", "vorbis"));
    }
    if k == "opus" {
        return ok(map("name", "opus", "muxer", "opus", "audio_only", true,
                      "supports_faststart", false, "default_vcodec", "", "default_acodec", "opus"));
    }
    if k == "aac" {
        return ok(map("name", "aac", "muxer", "adts", "audio_only", true,
                      "supports_faststart", false, "default_vcodec", "", "default_acodec", "aac"));
    }
    return err("unsupported container '" + string(name) + "' (supported: " + join(supported_containers(), ", ") + ")");
}

/// Infer container descriptor from an output file path extension.
public fn container_for_path(out_path: string) {
    let ext = path_ext(string(out_path)).trim().lower();
    if len(ext) == 0 {
        return err("cannot infer container format from path without extension: " + string(out_path));
    }
    return resolve_container(ext);
}

/// Convert a semantic quality setting ("low"|"medium"|"high"|"very_high"|"lossless"
/// or numeric 0..100 where 100 = best) into an encoder-specific CRF value.
public fn quality_to_crf(quality, family: string) {
    let t = type_of(quality);
    if t == "int" or t == "float" {
        let q = int(quality);
        if q < 0 or q > 100 {
            return err("numeric quality must be between 0 and 100, got " + string(q));
        }
        // Map 100 -> 14 (near-lossless), 0 -> 38 (low) for h264; shift +4 for h265, +8 for vp9/av1
        let base_crf = 38 - int((q * 24) / 100);
        if family == "h265" {
            base_crf = base_crf + 4;
        } elif family == "vp9" or family == "av1" {
            base_crf = base_crf + 8;
        }
        if base_crf < 0 {
            base_crf = 0;
        }
        if base_crf > 51 {
            base_crf = 51;
        }
        return ok(base_crf);
    }
    let s = string(quality).trim().lower();
    if s == "lossless" {
        return ok(0);
    }
    let offset = 0;
    if family == "h265" {
        offset = 4;
    } elif family == "vp9" or family == "av1" {
        offset = 8;
    }
    if s == "very_high" or s == "ultra" or s == "best" {
        return ok(16 + offset);
    }
    if s == "high" {
        return ok(20 + offset);
    }
    if s == "medium" or s == "balanced" or s == "default" {
        return ok(23 + offset);
    }
    if s == "low" or s == "small" or s == "fast" {
        return ok(29 + offset);
    }
    return err("unknown quality '" + string(quality) + "' (use low, medium, high, very_high, lossless, or 0..100)");
}

/// Convert a semantic audio quality setting to a sensible default bitrate
/// when no explicit audio bitrate was provided (lossless codecs ignore this).
public fn audio_quality_bitrate(quality, codec_name: string) -> string {
    if codec_name == "wav" or codec_name == "pcm24" or codec_name == "flac" or codec_name == "alac" {
        return "";
    }
    let t = type_of(quality);
    if t == "int" or t == "float" {
        let q = int(quality);
        if q >= 85 { return "320k"; }
        if q >= 65 { return "192k"; }
        if q >= 40 { return "128k"; }
        return "96k";
    }
    let s = string(quality).trim().lower();
    if s == "lossless" or s == "very_high" or s == "ultra" or s == "best" {
        return "320k";
    }
    if s == "high" {
        return "256k";
    }
    if s == "medium" or s == "balanced" or s == "default" {
        return "192k";
    }
    if s == "low" or s == "small" {
        return "96k";
    }
    return "192k";
}

/// Parse a resolution preset ("480p", "720p", "1080p", "1440p", "4k", "1920x1080")
/// into ok(map{width, height}).
public fn parse_resolution(spec: string) {
    let s = string(spec).trim().lower();
    if s == "360p" { return ok(map("width", 640, "height", 360)); }
    if s == "480p" or s == "sd" { return ok(map("width", 854, "height", 480)); }
    if s == "720p" or s == "hd" { return ok(map("width", 1280, "height", 720)); }
    if s == "1080p" or s == "fhd" { return ok(map("width", 1920, "height", 1080)); }
    if s == "1440p" or s == "2k" or s == "qhd" { return ok(map("width", 2560, "height", 1440)); }
    if s == "2160p" or s == "4k" or s == "uhd" { return ok(map("width", 3840, "height", 2160)); }
    let x = s.index_of("x");
    if x > 0 {
        let ws = s.slice(0, x).trim();
        let hs = s.slice(x + 1, len(s)).trim();
        try {
            let w = int(ws);
            let h = int(hs);
            if w > 0 and h > 0 {
                return ok(map("width", w, "height", h));
            }
        } catch (_e) {}
    }
    return err("invalid resolution '" + string(spec) + "' (use e.g. '720p', '1080p', '4k', or '1280x720')");
}

/// Normalize bitrate values: accepts int (bits/sec, e.g. 192000 -> "192000")
/// or string ("192k", "4M", "2500k"). Returns err on invalid/empty values.
public fn normalize_bitrate(v) {
    if v == null {
        return ok("");
    }
    let t = type_of(v);
    if t == "int" or t == "float" {
        let n = int(v);
        if n <= 0 {
            return err("bitrate must be positive, got " + string(n));
        }
        return ok(string(n));
    }
    let s = string(v).trim();
    if len(s) == 0 {
        return err("bitrate must not be empty");
    }
    if s.contains(" ") or s.contains("\r") or s.contains("\n") {
        return err("invalid bitrate: " + s);
    }
    return ok(s);
}
