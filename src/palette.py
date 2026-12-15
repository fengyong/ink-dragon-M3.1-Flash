"""东方水墨配色:宣纸白 / 深墨黑 / 朱砂红 / 赤金。

所有颜色以线性无关的 sRGB 0-1 浮点表达,由 palette 函数统一给出,
保证全片色彩分级一致。
"""
from __future__ import annotations

import numpy as np

# ---------------------------------------------------------------- 主色
PAPER = np.array([0.941, 0.914, 0.847], dtype=np.float32)   # 宣纸白(暖米白)
PAPER_DEEP = np.array([0.874, 0.839, 0.761], dtype=np.float32)  # 宣纸暗部/边缘
INK = np.array([0.055, 0.050, 0.047], dtype=np.float32)     # 深墨黑
INK_SOFT = np.array([0.145, 0.137, 0.129], dtype=np.float32)  # 淡墨
INK_MID = np.array([0.29, 0.28, 0.27], dtype=np.float32)   # 中墨(远山)
INK_FAR = np.array([0.55, 0.545, 0.535], dtype=np.float32)  # 极淡墨(远山)
CINNABAR = np.array([0.784, 0.243, 0.157], dtype=np.float32)  # 朱砂红
CINNABAR_DEEP = np.array([0.612, 0.161, 0.106], dtype=np.float32)
GOLD = np.array([0.839, 0.659, 0.322], dtype=np.float32)    # 赤金
GOLD_BRIGHT = np.array([0.957, 0.839, 0.557], dtype=np.float32)  # 金色高光
GOLD_DEEP = np.array([0.62, 0.44, 0.18], dtype=np.float32)  # 暗金
MIST = np.array([0.972, 0.969, 0.957], dtype=np.float32)   # 云雾白


def mix(a, b, t):
    """按 t(0..1)在 a、b 之间插值。"""
    t = np.clip(t, 0.0, 1.0)
    return a * (1.0 - t) + b * t


def mix_arrays(a: np.ndarray, b: np.ndarray, t: np.ndarray) -> np.ndarray:
    """逐像素插值,a/b 为 (3,) 或 (H,W,3),t 可为标量或 (H,W)。"""
    t = np.asarray(t, dtype=np.float32)
    if t.ndim == 2:
        t = t[..., None]
    return a * (1.0 - t) + b * t


def to_u8(arr: np.ndarray) -> np.ndarray:
    return np.clip(arr * 255.0 + 0.5, 0, 255).astype(np.uint8)


def from_u8(arr: np.ndarray) -> np.ndarray:
    return arr.astype(np.float32) / 255.0
