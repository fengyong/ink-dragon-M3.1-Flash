"""层叠水墨山脉:远淡近浓,带皴擦质感、笔锋边缘与山间白雾。"""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import zoom as scizoom

from .camera import Camera
from .ink import Canvas
from .noise import NoiseBank
from .palette import INK_FAR, INK_MID, INK_SOFT, MIST


class MountainLayer:
    """一层山。

    depth  : 视差深度(0 最近, 越大越远)
    height : 山峰高度(世界单位)
    base_y : 山脚基准线(世界坐标 y, 向下为正)
    gray   : 墨色浓度 0..1
    rough  : 山脊起伏强度
    """

    def __init__(self, depth: float, base_y: float, height: float, gray: float,
                 rough: float = 1.0, freq: float = 3.0, seed: int = 0,
                 fade: float = 0.62, ridge_w: float = 3.0, spikes: float = 0.0,
                 bottom: float = 80.0):
        self.depth = depth
        self.base_y = base_y
        self.height = height
        self.gray = gray
        self.rough = rough
        self.freq = freq
        self.seed = seed
        self.fade = fade
        self.ridge_w = ridge_w
        self.spikes = spikes
        self.bottom = bottom   # 山体下沿(世界坐标,自 base_y 向下)


def ridge_profile(layer: MountainLayer, bank: NoiseBank, x0: float, x1: float,
                  n: int = 1200, phase: float = 0.0) -> np.ndarray:
    """返回 n 个采样点的山脊线世界坐标 y(越小越高)。

    噪声坐标必须归一化:值噪声网格是 256 周期的,用世界坐标直接采样会
    产生高频"草丛"状伪影。
    """
    u = np.linspace(0.0, 1.0, n, dtype=np.float32) + phase
    n1 = bank.ridged(u * layer.freq, np.float32(layer.seed * 3.7 + 0.5),
                     octaves=5, idx=layer.seed % 9)
    n2 = bank.fbm(u * layer.freq * 2.7 + 11.0, np.float32(layer.seed * 1.3 + 5.0),
                  octaves=3, idx=(layer.seed + 4) % 9)
    prof = (n1 * 0.74 + n2 * 0.26)
    # 尖峰感:取幂让山峰更险峻
    prof = prof ** (1.0 + 1.6 * layer.spikes)
    prof = np.clip((prof - 0.12) / 0.88, 0.0, 1.0)
    y = layer.base_y - layer.height * prof * layer.rough
    return y


def render_layer(canvas: Canvas, cam: Camera, layer: MountainLayer, bank: NoiseBank,
                 time: float = 0.0, drift: float = 0.0) -> None:
    """渲染一层山到画布。"""
    W, H = canvas.w, canvas.h
    # 山脊在世界空间的横向范围(覆盖屏幕即可,多留余量给视差)
    margin = 0.6
    wx0 = cam.cx - (W * 0.5 / cam.scale_at(layer.depth)) * (1 + margin)
    wx1 = cam.cx + (W * 0.5 / cam.scale_at(layer.depth)) * (1 + margin)
    wx0 += drift
    wx1 += drift

    phase = drift / max(wx1 - wx0, 1e-3) * layer.freq
    ry = ridge_profile(layer, bank, wx0, wx1, n=1400, phase=phase)
    proj = cam.project(np.stack([np.linspace(wx0, wx1, 1400), ry], axis=1), layer.depth)
    sx, sy = proj[:, 0], proj[:, 1]
    ridge_screen_y = sy
    # 山体只在山脊下方一段距离内渐淡,下方留白(山间白雾)
    fall = max(layer.fade * layer.height, 40.0)

    # --- 半分辨率绘制山体阴影(远山呈淡灰,近山浓墨)
    div = 2
    hw, hh = W // div, H // div
    rxs = np.linspace(wx0, wx1, 1400)
    ridge_y_world = np.interp(np.linspace(wx0, wx1, hw), rxs, ry)
    proj = cam.project(np.stack([np.linspace(wx0, wx1, hw), ridge_y_world], axis=1),
                       layer.depth)
    ry_s = proj[:, 1] / div
    ys = np.arange(hh, dtype=np.float32)[:, None]
    depth_below = ys - ry_s[None, :]
    # 山体:脊线以下是实心墨染,下沿是一条平缓的横线(山脚),渐隐入白雾。
    # 渐隐必须相对"全局下沿"而不是逐列脊线,否则每个峰下方会拖出竖直幕布。
    bottom_y_world = layer.base_y + layer.bottom
    bproj = cam.project(np.array([[cam.cx, bottom_y_world]], np.float32), layer.depth)
    bottom_px = float(bproj[0, 1]) / div
    ramp_px = max(layer.fade * layer.height * cam.scale_at(layer.depth), 20.0)
    ramp = np.clip((bottom_px - ys) / ramp_px, 0.0, 1.0) ** 0.8
    alpha = (layer.gray * ramp) * (depth_below > -2.0)
    alpha = np.clip(alpha, 0, 1).astype(np.float32)

    # 皴擦质感:大块墨染 + 中频皴纹(低分辨率计算后上采样,省时)
    th, tw = max(4, hh // 2), max(4, hw // 2)
    yy, xx = np.mgrid[0:th, 0:tw].astype(np.float32)
    tex = bank.fbm(xx / tw * 5.0, yy / th * 4.0, octaves=3, idx=(layer.seed + 2) % 9)
    strokes = bank.fbm(xx / tw * 17.0, yy / th * 6.0, octaves=2, idx=(layer.seed + 6) % 9)
    tex = scizoom(tex, (hh / th, hw / tw), order=1)[:hh, :hw]
    strokes = scizoom(strokes, (hh / th, hw / tw), order=1)[:hh, :hw]
    alpha = alpha * (0.70 + 0.52 * tex) * (0.88 + 0.24 * strokes)
    alpha = np.clip(alpha, 0, 1)

    alpha_full = scizoom(alpha, (div, div), order=1)[:H, :W]
    if alpha_full.shape != (H, W):
        pad = np.zeros((H, W), np.float32)
        pad[:alpha_full.shape[0], :alpha_full.shape[1]] = alpha_full
        alpha_full = pad

    if layer.gray > 0.62:
        col = INK_SOFT
    elif layer.gray > 0.34:
        col = INK_MID
    else:
        col = INK_FAR
    canvas.composite(col, alpha_full, (0, 0, W, H))

    # --- 山脊笔锋线(全分辨率,带粗细变化)
    xs_full = sx
    ys_full = ridge_screen_y
    pts = np.stack([xs_full, ys_full], axis=1)
    keep = (pts[:, 0] > -200) & (pts[:, 0] < W + 200)
    pts = pts[keep]
    if len(pts) > 3:
        _draw_ridge_line(canvas, pts, layer, bank)


def _draw_ridge_line(canvas: Canvas, pts: np.ndarray, layer: MountainLayer,
                      bank: NoiseBank) -> None:
    """沿山脊画一条有提按变化的墨线。"""
    x0 = max(0, int(pts[:, 0].min()) - 6)
    y0 = max(0, int(pts[:, 1].min()) - 6)
    x1 = min(canvas.w, int(pts[:, 0].max()) + 7)
    y1 = min(canvas.h, int(pts[:, 1].max()) + 7)
    if x1 - x0 < 4 or y1 - y0 < 4:
        return
    img = Image.new("L", (x1 - x0, y1 - y0), 0)
    d = ImageDraw.Draw(img)
    n = len(pts)
    width = max(1.0, layer.ridge_w * (canvas.w / 3840.0) * (0.55 + 0.9 * layer.gray))
    for i in range(n - 1):
        t = i / max(n - 2, 1)
        # 提按:粗细随噪声起伏,峰顶略重
        w = width * (0.55 + 0.85 * (0.5 + 0.5 * np.sin(t * 37.0 + layer.seed)))
        w *= (0.7 + 0.6 * (1.0 - abs(t - 0.5) * 2.0) ** 2 * 0.4)
        d.line([(pts[i, 0] - x0, pts[i, 1] - y0),
                (pts[i + 1, 0] - x0, pts[i + 1, 1] - y0)],
               fill=255, width=max(1, int(round(w))))
    mask = np.asarray(img, dtype=np.float32) / 255.0
    a = mask * (0.30 + 0.55 * layer.gray)
    canvas.composite(INK_SOFT if layer.gray <= 0.5 else INK_MID, a, (x0, y0, x1, y1))


def render_mist(canvas: Canvas, cam: Camera, world_y: float, depth: float,
                height: float, strength: float = 0.75, color=MIST) -> None:
    """山间流动的白雾(全屏横向柔和带)。"""
    W, H = canvas.w, canvas.h
    sy = cam.project(np.array([[cam.cx, world_y]], np.float32), depth)[:, 1]
    yc = float(sy[0])
    hh = max(4, int(height * cam.scale_at(depth)))
    y0 = max(0, int(yc - hh * 0.5))
    y1 = min(H, int(yc + hh * 0.9))
    if y1 - y0 < 2:
        return
    ys = np.arange(y0, y1, dtype=np.float32)
    prof = np.exp(-((ys - yc) / (hh * 0.42 + 1e-3)) ** 2)
    a = (prof * strength)[:, None].repeat(W, axis=1)
    canvas.composite(color, a, (0, y0, W, y1))
