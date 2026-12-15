"""云雾:域扭曲 fBm 生成的墨云与云海,半分辨率计算后上采样。"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import zoom as scizoom

from .camera import Camera
from .ink import Canvas
from .noise import NoiseBank
from .palette import INK_SOFT, MIST


class CloudLayer:
    """一层云。

    depth   : 视差深度
    scale   : 云团尺度(世界单位越大云越大)
    speed   : 漂移速度(世界单位/秒)
    density : 不透明度
    band    : 垂直中心(世界 y)与厚度
    dark    : 0 = 纯白云雾,1 = 墨云(带浓墨顶缘)
    """

    def __init__(self, depth: float, center_y: float, thickness: float, scale: float,
                 speed: float = 6.0, density: float = 0.7, dark: float = 0.0,
                 seed: int = 0, threshold: float = 0.52, drift: float = 0.0):
        self.depth = depth
        self.center_y = center_y
        self.thickness = thickness
        self.scale = scale
        self.speed = speed
        self.density = density
        self.dark = dark
        self.seed = seed
        self.threshold = threshold
        self.drift = drift


def render_cloud_layer(canvas: Canvas, cam: Camera, layer: CloudLayer, bank: NoiseBank,
                       time: float, div: int = 2) -> None:
    W, H = canvas.w, canvas.h
    hw, hh = W // div, H // div
    # 世界坐标网格(半分辨率)
    step = 1.0 / cam.scale_at(layer.depth)
    x0 = cam.cx - W * 0.5 * step
    x1 = cam.cx + W * 0.5 * step
    y0 = cam.cy - H * 0.5 * step
    y1 = cam.cy + H * 0.5 * step
    xs = np.linspace(x0, x1, hw, dtype=np.float32)
    ys = np.linspace(y0, y1, hh, dtype=np.float32)
    X = xs[None, :] + time * layer.speed + layer.drift
    Y = ys[:, None] + time * layer.speed * 0.16

    fx = X / max(layer.scale, 1e-3)
    fy = Y / max(layer.scale, 1e-3) * 2.4
    wx, wy = bank.warp(fx, fy, strength=0.9, octaves=3, idx=(layer.seed + 3) % 9)
    n = bank.fbm(wx * 1.6, wy * 1.6, octaves=5, idx=layer.seed % 9)
    n2 = bank.fbm(wx * 4.1 + 3.0, wy * 4.1, octaves=3, idx=(layer.seed + 5) % 9)
    field = n * 0.76 + n2 * 0.24

    t0 = layer.threshold
    a = np.clip((field - t0) / 0.26, 0, 1)
    a = a * a * (3 - 2 * a)

    # 垂直分布:集中在 band 内
    cy = layer.center_y
    half = max(layer.thickness, 1e-3)
    vprof = np.exp(-((Y - cy) / half) ** 2)
    a *= vprof * layer.density

    # 墨云:顶部浓墨,底部留白
    if layer.dark > 0:
        grad = np.clip((Y - (cy - half * 0.85)) / max(half * 0.5, 1e-3), 0, 1)
        a *= (1.0 - 0.55 * layer.dark * grad * (0.4 + 0.9 * field))

    a = np.clip(a, 0, 1).astype(np.float32)

    a_full = scizoom(a, (div, div), order=1)[:H, :W]
    if a_full.shape != (H, W):
        pad = np.zeros((H, W), np.float32)
        pad[:min(H, a_full.shape[0]), :min(W, a_full.shape[1])] = a_full[:H, :W]
        a_full = pad

    if layer.dark > 0:
        # 墨云:先铺白雾,再叠浓墨顶
        canvas.composite(MIST, a_full * 0.85, (0, 0, W, H))
        ink_a = a * layer.dark * np.clip((field - t0 + 0.05) * 2.2, 0, 1)
        ink_a = scizoom(ink_a, (div, div), order=1)[:H, :W]
        if ink_a.shape != (H, W):
            pad = np.zeros((H, W), np.float32)
            pad[:min(H, ink_a.shape[0]), :min(W, ink_a.shape[1])] = ink_a[:H, :W]
            ink_a = pad
        canvas.composite(INK_SOFT, ink_a * 0.55, (0, 0, W, H))
    else:
        canvas.composite(MIST, a_full, (0, 0, W, H))


def render_cloud_sea(canvas: Canvas, cam: Camera, bank: NoiseBank, time: float,
                     world_y: float, depth: float, thickness: float,
                     density: float = 0.85, seed: int = 3) -> None:
    """云海:画面下部的翻涌云层(用于第三/第八幕)。"""
    layer = CloudLayer(depth=depth, center_y=world_y, thickness=thickness,
                       scale=520.0, speed=280.0, density=density, dark=0.25,
                       seed=seed, threshold=0.46)
    render_cloud_layer(canvas, cam, layer, bank, time)


def render_wipe_cloud(canvas: Canvas, cam: Camera, bank: NoiseBank, time: float,
                      progress: float, seed: int = 5) -> None:
    """第五幕:浓云从镜头前方掠过,短暂覆盖整个画面。"""
    W, H = canvas.w, canvas.h
    div = 2
    hw, hh = W // div, H // div
    xs = np.linspace(0, 1, hw, dtype=np.float32)[None, :]
    ys = np.linspace(0, 1, hh, dtype=np.float32)[:, None]
    # 云团随 progress 横穿画面
    cx = -0.45 + progress * 1.9
    fx = (xs - cx) * 2.4
    fy = (ys - 0.5) * 3.4
    wx, wy = bank.warp(fx, fy, strength=1.1, octaves=3, idx=seed % 9)
    n = bank.fbm(wx * 1.4, wy * 1.4, octaves=5, idx=seed % 9)
    n2 = bank.fbm(wx * 3.6, wy * 3.6, octaves=3, idx=(seed + 2) % 9)
    field = n * 0.7 + n2 * 0.3
    a = np.clip((field - 0.40) / 0.22, 0, 1)
    a = a * a * (3 - 2 * a)
    a_full = scizoom(a, (div, div), order=1)[:H, :W]
    if a_full.shape != (H, W):
        pad = np.zeros((H, W), np.float32)
        pad[:min(H, a_full.shape[0]), :min(W, a_full.shape[1])] = a_full[:H, :W]
        a_full = pad
    canvas.composite(MIST, np.clip(a_full * 1.05, 0, 1), (0, 0, W, H))
    ink_a = np.clip((field - 0.56) * 2.4, 0, 1) * a
    ink_a = scizoom(ink_a, (div, div), order=1)[:H, :W]
    if ink_a.shape != (H, W):
        pad = np.zeros((H, W), np.float32)
        pad[:min(H, ink_a.shape[0]), :min(W, ink_a.shape[1])] = ink_a[:H, :W]
        ink_a = pad
    canvas.composite(INK_SOFT, ink_a * 0.30, (0, 0, W, H))
