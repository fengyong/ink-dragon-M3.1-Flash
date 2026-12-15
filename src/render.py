"""渲染入口:多进程并行渲染 4K/60FPS 帧序列。

用法:
    .venv/bin/python -m src.render --quality preview --stride 4
    .venv/bin/python -m src.render --quality final --workers 8
"""
from __future__ import annotations

import argparse
import os
import time

import numpy as np
from PIL import Image

from .config import (FPS, FRAME_DIR, HEIGHT, QUALITY, QUALITY_STRIDE, TOTAL_FRAMES,
                     WIDTH, ensure_dirs, frame_size)
from .palette import to_u8

_WORKER = {}


def _init_worker(quality: str, out_dir: str) -> None:
    from .scenes import Scene
    w, h = frame_size(quality)
    _WORKER["scene"] = Scene(w, h, quality)
    _WORKER["out"] = out_dir


def _render_one(frame: int) -> tuple[int, str]:
    scene = _WORKER["scene"]
    t0 = time.time()
    arr = scene.render_frame(frame)
    path = os.path.join(_WORKER["out"], f"frame_{frame:05d}.png")
    Image.fromarray(to_u8(arr)).save(path, compress_level=1)
    return frame, path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quality", default=QUALITY, choices=["preview", "draft", "final"])
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=None)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 2))
    ap.add_argument("--out", default=FRAME_DIR)
    ap.add_argument("--stride", type=int, default=None,
                    help="每隔 N 帧渲染一张(预览用)")
    args = ap.parse_args()

    ensure_dirs()
    os.makedirs(args.out, exist_ok=True)
    w, h = frame_size(args.quality)
    stride = args.stride if args.stride is not None else QUALITY_STRIDE[QUALITY]
    end = args.end if args.end is not None else TOTAL_FRAMES
    frames = list(range(args.start, end, stride))

    print(f"[render] {args.quality} {w}x{h} frames={len(frames)} "
          f"({frames[0]}..{frames[-1]}) workers={args.workers}", flush=True)
    t0 = time.time()
    done = 0
    if args.workers <= 1:
        _init_worker(args.quality, args.out)
        for f in frames:
            _, p = _render_one(f)
            done += 1
            _tick(done, len(frames), t0, p)
    else:
        import multiprocessing as mp
        ctx = mp.get_context("spawn")
        with ctx.Pool(args.workers, initializer=_init_worker,
                      initargs=(args.quality, args.out)) as pool:
            for _, p in pool.imap_unordered(_render_one, frames, chunksize=1):
                done += 1
                _tick(done, len(frames), t0, p)
    dt = time.time() - t0
    print(f"[render] done {done} frames in {dt:.1f}s "
          f"({dt / max(done, 1):.2f}s/frame)", flush=True)


def _tick(done: int, total: int, t0: float, path: str) -> None:
    if done % 10 == 0 or done == total:
        el = time.time() - t0
        eta = el / max(done, 1) * (total - done)
        print(f"[render] {done}/{total} {os.path.basename(path)} "
              f"elapsed={el:.0f}s eta={eta:.0f}s", flush=True)


if __name__ == "__main__":
    main()
