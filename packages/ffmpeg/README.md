# ffmpeg for Spid3r

**Full-stack FFmpeg toolkit for the Spid3r programming language** — universal media conversion, trimming, GIFs, thumbnails, screen & camera recording, RTMP/HLS/DASH streaming, subtitles, metadata, loudness normalization, video stabilization, parallel batch processing, live progress tracking, and a complete fluent command builder. If ffmpeg can do it, this package can do it — and anything this package doesn't name yet is one `raw` call away.

```
spkg install ffmpeg
spkg tool install ffmpeg        # also installs the `sffmpeg` CLI
```

Requires FFmpeg (`ffmpeg` + `ffprobe`) installed and on `PATH`, or located via `FFMPEG_PATH` / `FFPROBE_PATH` / `FFPLAY_PATH`, or pinned at runtime with `ff.use_binary("ffmpeg", path)`.

---

## High-Level Media Processing API (`import "ffmpeg/media" as media;`)

Need clean, native-feeling **muxing**, **audio/video encoding**, **structured probing**, **live progress**, and **cancellation** without ever writing FFmpeg CLI flags? Import the high-level `media` facade directly from this same package:

```spid3r
import "ffmpeg/media" as media;

fn main() {
    // 1. Structured probing (MediaInfo, VideoStream, AudioStream, SubtitleStream)
    let info = media.probe("clip.mp4").unwrap();
    println(info.summary());

    // 2. Lossless H.264 + AAC -> MP4 mux (auto aac_adtstoasc & +faststart)
    media.mux("video.h264", "audio.aac", "output.mp4");

    // 3. Multi-track MKV mux with language tags & subtitles
    media.muxer()
        .add_video("video.h264")
        .add_audio("english.aac", map("language", "eng", "title", "English"))
        .add_subtitle("subs.srt", map("language", "eng"))
        .container("mkv")
        .shortest(true)
        .save("movie.mkv");

    // 4. Semantic audio & video encoding (MP3/AAC/WAV/FLAC, H.264/H.265/VP9/AV1)
    media.encode_audio("master.wav", "podcast.mp3", map("bitrate", "192k", "sample_rate", 44100));
    media.encode_audio("master.wav", "archive.flac", map("quality", "lossless"));

    // 5. Async cancellable job with live progress
    let job = media.open("raw.mov")
        .video_codec("h265")
        .resolution("1080p")
        .fps(30.0)
        .quality("high")
        .audio_codec("aac")
        .audio_bitrate("192k")
        .on_progress(fn(p) { println(p.format()); })
        .start("final.mp4")
        .unwrap();
    // job.cancel(); // cancels FFmpeg subprocess cleanly
    let res = job.wait().unwrap();
    println("Status: " + res.status);
}
```

See `examples/media_*.mt` and `tests/test_media_unit.mt` / `tests/test_media_live.mt`.

---

## Quickstart (library)

```spid3r
import "ffmpeg/lib" as ff;

fn main() {
    // inspect any media file
    let info = ff.media_info("video.avi");
    if info.is_ok() {
        let i = info.unwrap();
        println("duration=" + ff.fstr(float(i["duration"]), 1) + "s "
            + string(i["width"]) + "x" + string(i["height"])
            + " codec=" + string(i["video_codec"]));
    }

    // universal converter — codec defaults follow the output extension
    ff.convert("video.avi", "out.mp4", map("preset", "h264_web"));

    // one-liners for everything else
    ff.trim("in.mp4", "clip.mp4", "00:00:10", "00:00:25", map());
    ff.gif("in.mp4", "out.gif", map("fps", 12.0, "width", 480));
    ff.extract_audio("movie.mp4", "soundtrack.mp3", map());
    ff.thumbnail("in.mp4", "poster.jpg", "00:01:23", map());
    ff.compress("big.mp4", "small.mp4", 50.0, map());
    ff.normalize_audio("voice.wav", "voice_clean.wav", map());
    return 0;
}
```

Every operation returns `ok(map)` / `err(string)`; success maps carry `output`,
`command`, `duration_ms` and a parsed `progress` block (percent, fps, speed, eta).

## Quickstart (CLI)

```bash
sffmpeg info movie.mkv --json
sffmpeg convert movie.avi out.mp4 --preset h264_web
sffmpeg trim movie.mp4 clip.mp4 --from 00:00:10 --to 00:00:25
sffmpeg gif movie.mp4 out.gif --fps 15 --w 480
sffmpeg compress big.mp4 small.mp4 --mb 50
sffmpeg audio movie.mp4 soundtrack.mp3
sffmpeg thumb movie.mp4 poster.png --at 00:01:23
sffmpeg normalize voice.wav voice.wav --json
sffmpeg record screen screencast.mp4 --fps 30 --dur 60
sffmpeg hls stream.mp4 ./hls_out --seg 6
sffmpeg pull https://example.org/live.m3u8 saved.mp4
sffmpeg batch ./avi_dir mp4 --exts avi,mov --workers 4
sffmpeg run -- -i raw.mov -vf cropdetect -f null -      # full raw passthrough
```

## The fluent builder — 100% of ffmpeg, forever

`FfmpegCmd` mirrors ffmpeg's argument model: options attach to the next
`input()`/`output()`, globals are emitted first, and every method chains.
Anything the builder doesn't know yet goes through `raw()` verbatim — so new
ffmpeg flags, exotic filters and private builds all work the day ffmpeg
adds them:

```spid3r
let res = ff.cmd()
    .global_raw("-hide_banner")
    .input_at("raw.mov", "00:02:00")          // fast seek: -ss before -i
    .input_hwaccel("auto")
    .video_codec("libx264").crf(20).preset("slow")
    .vf("scale=1920:-2,hue=h=15")
    .audio_codec("aac").audio_bitrate("192k")
    .movflags("+faststart")
    .output("out.mp4")
    .run();
```

For absolute control, `ff.run_raw(argv)` executes ffmpeg with untouched arguments.

## What's inside

| Module | Surface |
| --- | --- |
| `lib` | Single-import facade for the whole API (~150 functions) |
| `core` | Binary discovery (`PATH`/env/`where`/`which`), managed run engine, progress parsing, time/number/escaping helpers |
| `builder` | `FfmpegCmd` fluent builder + `cmd()`/`from_argv()` factories |
| `probe` | `media_info`, streams, duration, dimensions, fps, codecs, frames, chapters, tags, `probe_raw` |
| `presets` | x264/x265/VP9/AV1/ProRes/audio presets, GPU encoder auto-selection (NVENC/QuickSync/AMF/VideoToolbox/VAAPI) |
| `filters` | Filter-graph string builders: scale/crop/pad/rotate/overlay/drawtext/eq/blur/loudnorm/atempo/pip/xfade... |
| `tasks` | ~75 high-level operations: convert, trim, resize, crop, rotate, speed, reverse, boomerang, loop, fade, blur, stabilize, watermark, PiP, side-by-side, blurred fill, audio suite, GIF pipeline, thumbnails, contact sheets, slideshows, concat, compress, cover art, download |
| `progress` | Enriched tracking: percent, fps, speed, ETA, finished flag, human-readable line |
| `streams` | RTMP push (YouTube/Twitch), RTSP/SRT/UDP, HLS/DASH packaging, stream pulling, live segment recording |
| `devices` | Screen/webcam/mic capture per OS (gdigrab/dshow, avfoundation, x11grab/v4l2/pulse), device enumeration, ffplay wrapper |
| `subs` | List/extract/convert/burn-in/shift/soft-attach subtitles |
| `meta` | Tags read/write (incl. in-place), metadata stripping, chapters |
| `batch` | Directory conversions with parallel workers (`spawn` + channels), raw job runner |
| `cli` | The `sffmpeg` command line tool |

## Hardware acceleration

```spid3r
// GPU encode — picks NVENC / QuickSync / AMF / VideoToolbox / VAAPI per OS
ff.convert("in.mov", "out.mp4", map("gpu", true, "gpu_family", "h264", "crf", 23));

// GPU decode
ff.convert("in.mov", "out.mp4", map("hwaccel", "auto"));
```

## Progress tracking

The managed engine runs every operation with `-progress pipe:1` and parses the
machine stream, so results include live percent/fps/speed/ETA:

```spid3r
let res = ff.convert("long.mkv", "out.mp4", map());
let p = res.unwrap()["progress"];
println(string(p["percent"]) + "% at " + string(p["speed"]) + "x, eta " + string(p["eta"]));
```

## Parallel batch processing

```spid3r
let summary = ff.batch_convert("./clips", "./clips/mp4", list("avi", "mov"), "mp4",
    map("workers", 4, "preset", "h264_web"));
println(ff.batch_summary_line(summary.unwrap()));   // "12 ok / 0 failed / 12 total in 92134 ms"
```

## Engine compatibility

The package is pure Spid3r (no FFI) and runs on the tree interpreter, the
bytecode VM and native AOT builds. Process spawning requires a real OS
process, so wasm32 targets are not supported for execution tasks (probing
pure helpers still works).

## Configuration

| Env var | Meaning |
| --- | --- |
| `FFMPEG_PATH`, `FFPROBE_PATH`, `FFPLAY_PATH` | Explicit binary paths |
| `SPID3R_FFMPEG`, `SPID3R_FFPROBE`, `SPID3R_FFPLAY` | Same, higher priority (settable via `ff.use_binary`) |

## Publishing notes

Package name `ffmpeg` is owned by the first publisher in the spkg registry's
`owners.toml`. Source lives in its own GitHub repo — tag `v0.1.0` and open a
Publish Package issue on [spid3r-spkg](https://github.com/spid3r-spkg/spid3r-spkg.github.io).

## License

MIT — see [LICENSE](LICENSE).
