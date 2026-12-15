"""宣纸:暖米白底、纤维质感、云斑、边缘旧化。

整片共用一张静态底纸(带缓存),保证宣纸纤维在镜头运动中保持"纸上感"。
"""
from __future__ import annotations

import os

import numpy as np
from PIL import Image

from .noise import NoiseBank, grid_coords
from .palette import PAPER, PAPER_DEEP


def generate_paper(w: int, h: int, seed: int = 17) -> np.ndarray:
    """返回 (h,w,3) float32 宣纸底色。"""
    bank = NoiseBank(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

    # 大块云斑(纸浆不均)
    nx, ny = grid_coords(h, w, 3.2)
    cloud = bank.fbm(nx, ny, octaves=5, idx=1)
    # 中频纤维团
    nx2, ny2 = grid_coords(h, w, 14.0)
    mid = bank.fbm(nx2, ny2, octaves=4, idx=2)

    base = np.empty((h, w, 3), dtype=np.float32)
    shade = (cloud - 0.5) * 0.075 + (mid - 0.5) * 0.035
    for c in range(3):
        base[..., c] = PAPER[c] + shade * (1.0 - 0.25 * c)

    # 纤维:两组各向异性噪声(横向拉丝 + 纵向拉丝),制造宣纸的纤维交织
    fh = bank.fbm(xx / w * 520.0, yy / h * 7.0, octaves=3, idx=3)
    fv = bank.fbm(xx / w * 9.0, yy / h * 460.0, octaves=3, idx=4)
    fiber = (fh - 0.5) * 0.026 + (fv - 0.5) * 0.020
    # 少量长纤维(亮丝)
    streak = np.clip((bank.fbm(xx / w * 190.0, yy / h * 3.0, octaves=2, idx=5) - 0.62) * 4.0, 0, 1)
    fiber += streak * 0.010
    base += fiber[..., None]

    # 随机纸屑/斑点
    rng = np.random.default_rng(seed + 99)
    n_speck = int(h * w * 0.00035)
    sx = rng.integers(0, w, n_speck)
    sy = rng.integers(0, h, n_speck)
    strength = rng.random(n_speck).astype(np.float32) * 0.10 + 0.02
    for k in range(n_speck):
        y, x = sy[k], sx[k]
        y0 = max(0, y - 1); y1 = min(h, y + 2)
        x0 = max(0, x - 1); x1 = min(w, x + 2)
        base[y0:y1, x0:x1] -= strength[k]

    # 轻微污渍(茶色晕)
    for _ in range(6):
        cx = rng.uniform(0, 1) * w
        cy = rng.uniform(0, 1) * h
        rad = rng.uniform(0.08, 0.26) * w
        d = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) / rad
        blot = np.clip(1.0 - d, 0, 1) ** 2 * rng.uniform(0.012, 0.03)
        base -= blot[..., None] * np.array([0.9, 0.95, 1.0], np.float32)

    # 边缘旧化(四周略暗、略暖)
    ex = np.minimum(xx / w, 1 - xx / w)
    ey = np.minimum(yy / h, 1 - yy / h)
    edge = np.clip(1.0 - np.minimum(ex / 0.06, ey / 0.06), 0, 1)
    base *= (1.0 - 0.055 * edge[..., None])
    base += (1.0 - edge[..., None]) * np.array([0.012, 0.004, -0.004], np.float32)

    # 暗角
    r = np.sqrt(((xx / w) - 0.5) ** 2 * 1.15 + ((yy / h) - 0.5) ** 2)
    vig = np.clip(1.0 - (r - 0.34) * 0.42, 0.72, 1.0)
    base *= vig[..., None]
    base += (PAPER_DEEP - PAPER)[None, None, :] * (1.0 - vig[..., None]) * 0.35

    return np.clip(base, 0.0, 1.0).astype(np.float32)


def load_or_build_paper(w: int, h: int, seed: int = 17, cache_dir: str | None = None) -> np.ndarray:
    path = None
    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)
        path = os.path.join(cache_dir, f"paper_{w}x{h}_{seed}.png")
        if os.path.exists(path):
            img = Image.open(path).convert("RGB")
            return np.asarray(img, dtype=np.float32) / 255.0
    arr = generate_paper(w, h, seed)
    if path:
        Image.fromarray((np.clip(arr, 0, 1) * 255).astype(np.uint8)).save(path)
    return arr
