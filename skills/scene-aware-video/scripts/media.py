"""Sample a local reference or replace a video's entire soundtrack with a mix."""

import argparse
from array import array
from fractions import Fraction
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import wave


def executable():
    binary = os.environ.get("FFMPEG") or shutil.which("ffmpeg")
    if not binary:
        try:
            import imageio_ffmpeg
        except ImportError as exc:
            raise ValueError("Install FFmpeg or imageio-ffmpeg, or set FFMPEG.") from exc
        binary = imageio_ffmpeg.get_ffmpeg_exe()
    resolved = shutil.which(binary)
    if not resolved:
        raise ValueError(f"Cannot find FFmpeg executable: {binary}")
    return str(Path(resolved).resolve())


def run(*args, cwd=None):
    cmd = [executable(), "-hide_banner", "-nostdin", "-nostats", "-n", *args]
    proc = subprocess.run(cmd, cwd=cwd, capture_output=True, encoding="utf-8", errors="replace")
    if proc.returncode:
        raise ValueError("FFmpeg failed:\n" + proc.stderr[-1600:].strip())
    return proc.stdout, proc.stderr


def local(path):
    if str(path).startswith(("//", "\\\\")) or "://" in str(path):
        raise ValueError("Use a local file path.")
    return Path(path).absolute()


def source(path):
    path = local(path)
    if not path.is_file():
        raise ValueError(f"Missing input file: {path}")
    return ["-protocol_whitelist", "file", "-i", str(path)]


def picture(path):
    # Container duration may include trailing audio. Use video packet presentation
    # timestamps, which can be out of order when the codec uses B-frames.
    packets, log = run(*source(path), "-map", "0:V:0", "-c:v", "copy", "-f", "framecrc", "-")
    tb = re.search(r"^#tb 0:\s*(\d+/\d+)", packets, re.M)
    codec = re.search(r"^#codec_id 0:\s*(\S+)", packets, re.M)
    times = [(int(t), int(n)) for t, n in re.findall(
        r"^0,\s*-?\d+,\s*(-?\d+),\s*(\d+),", packets, re.M
    )]
    if not (tb and codec and times):
        raise ValueError("Missing video timestamps. Export a timed video first.")
    scale = Fraction(tb.group(1))
    first = min(times)[0]
    last, length = max(times)
    if not length:
        previous = max((t for t, _ in times if t < last), default=last)
        length = last - previous
    duration = float((last + length - first) * scale)
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError("Cannot determine picture duration.")
    audio = bool(re.search(r"^\s*Stream #0:\d+[^\n]*: Audio:", log, re.M))
    return codec.group(1), float(first * scale), duration, audio


def db(value):
    return round(20 * math.log10(value / 32768), 2) if value else None


def levels(path):
    """Whole-mix digital levels. Null denotes digital silence."""
    with wave.open(str(path), "rb") as wav:
        while True:
            time = wav.tell() / wav.getframerate()
            block = array("h", wav.readframes(wav.getframerate() // 2))
            if not block:
                break
            if sys.byteorder == "big":
                block.byteswap()
            rms = math.sqrt(sum(x * x for x in block) / len(block))
            yield {"time_s": time, "rms_dbfs": db(rms), "peak_dbfs": db(max(map(abs, block)))}


def inspect(args):
    if not math.isfinite(args.step) or args.step <= 0 or args.max_frames < 1:
        raise ValueError("Use positive step and max-frames values.")
    directory = local(args.outdir)
    directory.mkdir(parents=True, exist_ok=True)
    if any(directory.iterdir()):
        raise ValueError("Choose a new or empty output directory.")
    codec, offset, duration, has_audio = picture(args.input)
    step = max(args.step, duration / args.max_frames)
    # Preserve actual sampled PTS instead of assigning nominal times to VFR frames.
    filters = (f"setpts=PTS-STARTPTS,select='gte(t,selected_n*{step})',"
               "scale='min(960,iw)':-2,showinfo")
    options = ["-map", "0:V:0", "-vf", filters, "-fps_mode", "passthrough",
               "-q:v", "3", "-frames:v", str(args.max_frames), "frame-%06d.jpg"]
    if has_audio:
        # Mono stays mono, since FFmpeg lowers it by 3 dB when spreading it to stereo.
        sync = (f"asetpts=PTS-({offset})/TB,aresample=48000:async=1:first_pts=0,apad,"
                "aformat=channel_layouts=mono|stereo")
        options += ["-map", "0:a:0", "-af", sync, "-t", f"{duration:.9f}",
                    "-c:a", "pcm_s16le", "reference.wav"]
    _, log = run(*source(args.input), *options, cwd=directory)
    tb = re.search(r"showinfo[^\n]+config in time_base:\s*(\d+/\d+)", log)
    pts = re.findall(r"showinfo[^\n]+ n:\s*\d+\s+pts:\s*(-?\d+)\s", log)
    images = sorted(directory.glob("frame-*.jpg"))
    if not images or not tb or len(pts) < len(images):
        raise ValueError("Could not match decoded frames to timestamps.")
    scale = Fraction(tb.group(1))
    frames = [{"time_s": round(float(int(t) * scale), 6), "file": path.name}
              for t, path in zip(pts, images)]
    report = {
        "duration_s": round(duration, 6), "video_codec": codec, "step_s": step,
        "frames": frames, "audio": "reference.wav" if has_audio else None,
        "levels": list(levels(directory / "reference.wav")) if has_audio else [],
    }
    with (directory / "report.json").open("x", encoding="utf-8") as out:
        json.dump(report, out, ensure_ascii=False, indent=2)
        out.write("\n")
    print(f"{len(frames)} frames, {duration:.3f} s, audio={has_audio}. See {directory / 'report.json'}")


def mux(args):
    out = local(args.output)
    if out.suffix.lower() != ".mp4" or out.exists() or out.is_symlink():
        raise ValueError("Choose a new .mp4 output path.")
    mix = local(args.mix)
    with wave.open(str(mix), "rb") as wav:
        audio_duration = wav.getnframes() / wav.getframerate()
    if audio_duration <= 0:
        raise ValueError("Empty mix.")
    codec, offset, duration, _ = picture(args.input)
    delta = duration - audio_duration
    if abs(delta) > 0.1:
        change = "pad with silence" if delta > 0 else "trim the tail"
        print(f"Warning: mix {audio_duration:.3f} s, video {duration:.3f} s. Will {change} "
              f"by {abs(delta):.3f} s. Check dialogue sync.", file=sys.stderr)
    video = ["-c:v", "copy"] if codec in {"h264", "hevc", "av1"} else [
        "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-c:v", "libx264",
        "-pix_fmt", "yuv420p", "-crf", "18", "-fps_mode", "passthrough",
    ]
    out.parent.mkdir(parents=True, exist_ok=True)
    # Explicit mapping prevents the old dialogue playing underneath the new mix.
    run("-itsoffset", f"{-offset:.9f}", *source(args.input), *source(mix),
        "-map", "0:V:0", "-map", "1:a:0", "-map_metadata", "-1", "-map_chapters", "-1",
        *video, "-af", f"aresample=48000,apad,atrim=duration={duration:.9f}",
        "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", str(out))
    print(f"{out} ({duration:.3f} s, {video[1] if video[0] == '-c:v' else 'H.264'}, AAC)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(required=True)
    sample = subs.add_parser("inspect", help="Extract frames and any first audio stream.")
    sample.add_argument("input")
    sample.add_argument("outdir", help="New or empty folder.")
    sample.add_argument("--step", type=float, default=1, help="Target spacing in seconds (default 1).")
    sample.add_argument("--max-frames", type=int, default=60,
                        help="Widen spacing for long clips to stay below this cap (default 60).")
    sample.set_defaults(action=inspect)
    replace = subs.add_parser("mux", help="Replace all audio with a finished mix, padded or trimmed.")
    replace.add_argument("input")
    replace.add_argument("mix", help="PCM WAV aligned to picture start.")
    replace.add_argument("output", help="New .mp4 path.")
    replace.set_defaults(action=mux)
    args = parser.parse_args()
    try:
        args.action(args)
    except (ValueError, OSError, RuntimeError, EOFError, wave.Error) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
