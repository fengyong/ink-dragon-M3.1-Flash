"""把帧序列 + 原创音轨封装为 MP4。

用法:
    .venv/bin/python -m src.build --frames assets/frames --audio assets/audio/molong.wav \
        --out out/墨龙_4K60.mp4
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess

from .config import AUDIO_DIR, FPS, FRAME_DIR, OUT_DIR, TOTAL_FRAMES, ensure_dirs


def frame_pattern(frame_dir: str, width: int) -> str:
    """按帧号位数匹配实际文件名。"""
    files = [f for f in os.listdir(frame_dir) if f.startswith("frame_") and f.endswith(".png")]
    if not files:
        raise SystemExit(f"no frames found in {frame_dir}")
    digits = len(os.path.splitext(files[0])[0].split("_")[-1])
    return os.path.join(frame_dir, f"frame_%0{digits}d.png")


def build(frame_dir: str, audio: str | None, out_path: str, crf: int = 17,
          preset: str = "slow", fps: int = FPS, extra: list[str] | None = None) -> str:
    ensure_dirs()
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    pat = frame_pattern(frame_dir, 0)
    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
           "-framerate", str(fps), "-i", pat]
    if audio and os.path.exists(audio):
        cmd += ["-i", audio]
    cmd += ["-c:v", "libx264", "-preset", preset, "-crf", str(crf),
            "-pix_fmt", "yuv420p", "-movflags", "+faststart"]
    if audio and os.path.exists(audio):
        cmd += ["-c:a", "aac", "-b:a", "256k", "-ar", "48000", "-ac", "2", "-shortest"]
    else:
        cmd += ["-an"]
    cmd += (extra or [])
    cmd += [out_path]
    print("[build]", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    size = os.path.getsize(out_path)
    print(f"[build] wrote {out_path} ({size / 1e6:.1f} MB)", flush=True)
    return out_path


def probe(path: str) -> dict:
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries",
                          "format=duration,size,bit_rate",
                          "-show_entries", "stream=codec_name,width,height,r_frame_rate,"
                          "nb_frames,sample_rate,channels",
                          "-of", "default=noprint_wrappers=1", path],
                         capture_output=True, text=True, check=True)
    info = {"raw": out.stdout}
    for line in out.stdout.splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            info[k] = v
    return info


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", default=FRAME_DIR)
    ap.add_argument("--audio", default=os.path.join(AUDIO_DIR, "molong.wav"))
    ap.add_argument("--out", default=os.path.join(OUT_DIR, "molong_4k60.mp4"))
    ap.add_argument("--crf", type=int, default=17)
    ap.add_argument("--preset", default="slow")
    ap.add_argument("--fps", type=int, default=FPS)
    ap.add_argument("--probe-only", action="store_true")
    args = ap.parse_args()

    if args.probe_only:
        print(probe(args.out))
        return
    build(args.frames, args.audio, args.out, args.crf, args.preset, args.fps)
    print(probe(args.out))


if __name__ == "__main__":
    main()
