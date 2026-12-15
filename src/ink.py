"""水墨笔触引擎。

把几何形状转成"墨":宣纸上的浓淡、干湿、洇边(晕染)、飞白、积墨(边缘加深)。
全部为 numpy + PIL 的纯程序化实现。
"""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter, map_coordinates, zoom

from .noise import NoiseBank

# ---------------------------------------------------------------- 曲线工具


def bezier_quad(p0, p1, p2, n: int = 24) -> np.ndarray:
    p0, p1, p2 = (np.asarray(p, dtype=np.float32) for p in (p0, p1, p2))
    t = np.linspace(0.0, 1.0, n, dtype=np.float32)[:, None]
    return (1 - t) ** 2 * p0 + 2 * (1 - t) * t * p1 + t**2 * p2


def bezier_cubic(p0, p1, p2, p3, n: int = 32) -> np.ndarray:
    p0, p1, p2, p3 = (np.asarray(p, dtype=np.float32) for p in (p0, p1, p2, p3))
    t = np.linspace(0.0, 1.0, n, dtype=np.float32)[:, None]
    return ((1 - t) ** 3 * p0 + 3 * (1 - t) ** 2 * t * p1
            + 3 * (1 - t) * t**2 * p2 + t**3 * p3)


def catmull_rom(points, n_per_seg: int = 12, closed: bool = False) -> np.ndarray:
    """Catmull-Rom 样条,返回 (N,2) 采样点。"""
    pts = np.asarray(points, dtype=np.float32)
    if len(pts) < 2:
        return pts.copy()
    if closed:
        ext = np.vstack([pts[-1], pts, pts[0], pts[1]])
        segs = len(pts)
    else:
        ext = np.vstack([pts[0] + (pts[0] - pts[1]), pts, pts[-1] + (pts[-1] - pts[-2])])
        segs = len(pts) - 1
    out = []
    for i in range(segs):
        p0, p1, p2, p3 = ext[i], ext[i + 1], ext[i + 2], ext[i + 3]
        t = np.linspace(0.0, 1.0, n_per_seg, endpoint=False, dtype=np.float32)[:, None]
        out.append(0.5 * ((2 * p1) + (-p0 + p2) * t
                          + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t**2
                          + (-p0 + 3 * p1 - 3 * p2 + p3) * t**3))
    out.append(ext[-2][None, :])
    return np.concatenate(out, axis=0)


def normals_of(points: np.ndarray) -> np.ndarray:
    """二维法向(左手侧)。"""
    d = np.gradient(points, axis=0)
    ln = np.linalg.norm(d, axis=1, keepdims=True)
    ln[ln < 1e-6] = 1.0
    d = d / ln
    return np.stack([-d[:, 1], d[:, 0]], axis=1)


def ribbon_polygon(points: np.ndarray, widths: np.ndarray, nrm: np.ndarray | None = None):
    """把中心线加宽成闭合多边形(左半 + 右半)。"""
    if nrm is None:
        nrm = normals_of(points)
    left = points + nrm * widths[:, None]
    right = points - nrm * widths[:, None]
    return np.vstack([left, right[::-1]])


def stroke_poly(pts: np.ndarray, widths: np.ndarray) -> np.ndarray:
    """中心线 + 宽度序列 → 闭合多边形(用于锥形笔画)。"""
    pts = np.asarray(pts, dtype=np.float32)
    widths = np.asarray(widths, dtype=np.float32).ravel()
    if widths.shape[0] != pts.shape[0]:
        widths = np.interp(np.linspace(0, 1, pts.shape[0]),
                           np.linspace(0, 1, widths.shape[0]), widths)
    nrm = normals_of(pts)
    left = pts + nrm * widths[:, None]
    right = pts - nrm * widths[:, None]
    return np.vstack([left, right[::-1]])


def taper(width: float, n: int, head: float = 1.0, tail: float = 0.0,
          power: float = 1.0) -> np.ndarray:
    """起笔/收笔的宽度包络。"""
    t = np.linspace(0.0, 1.0, n, dtype=np.float32)
    env = np.ones(n, dtype=np.float32)
    if head < 1.0:
        env *= (1.0 - (1.0 - head) * np.clip(t / 0.12, 0, 1) ** 0.6)
    if tail > 0.0:
        env *= (1.0 - (1.0 - tail) * np.clip((1 - t) / 0.18, 0, 1) ** 0.7)
    return (env * width * (1.0 + 0.06 * np.sin(t * np.pi * 3.0))) ** power


# ---------------------------------------------------------------- 画布


class Canvas:
    """线性空间浮点画布(H,W,3)。"""

    def __init__(self, w: int, h: int, bg=(0.0, 0.0, 0.0)):
        self.w = w
        self.h = h
        self.pix = np.empty((h, w, 3), dtype=np.float32)
        self.pix[:] = np.asarray(bg, dtype=np.float32)

    def fill(self, color) -> None:
        self.pix[:] = np.asarray(color, dtype=np.float32)

    def composite(self, color, alpha: np.ndarray, bbox) -> None:
        """在 bbox 内做 over 合成。alpha 为 (bh,bw) 的 0..1 数组。"""
        x0, y0, x1, y1 = bbox
        if x1 <= x0 or y1 <= y0:
            return
        a = alpha.astype(np.float32)[..., None]
        col = np.asarray(color, dtype=np.float32).reshape(1, 1, 3)
        dst = self.pix[y0:y1, x0:x1]
        dst *= 1.0 - a
        dst += col * a

    def composite_over(self, src: np.ndarray, alpha: np.ndarray, bbox) -> None:
        """把一块已着色的 RGB 贴图按 alpha 叠上去。"""
        x0, y0, x1, y1 = bbox
        a = alpha.astype(np.float32)[..., None]
        dst = self.pix[y0:y1, x0:x1]
        dst *= 1.0 - a
        dst += src * a

    def crop(self, bbox):
        x0, y0, x1, y1 = bbox
        return self.pix[y0:y1, x0:x1]


# ---------------------------------------------------------------- 遮罩绘制


def mask_from_polys(w: int, h: int, polys, bbox=None) -> tuple[np.ndarray, tuple]:
    """把多边形组画成 0..1 的遮罩,返回 (mask, bbox)。"""
    if bbox is None:
        xs = [p[0] for poly in polys for p in poly]
        ys = [p[1] for poly in polys for p in poly]
        if not xs:
            return np.zeros((0, 0), np.float32), (0, 0, 0, 0)
        x0 = int(np.floor(min(xs))) - 2
        y0 = int(np.floor(min(ys))) - 2
        x1 = int(np.ceil(max(xs))) + 3
        y1 = int(np.ceil(max(ys))) + 3
        x0 = max(0, x0)
        y0 = max(0, y0)
        x1 = min(w, x1)
        y1 = min(h, y1)
        bbox = (x0, y0, x1, y1)
    x0, y0, x1, y1 = bbox
    if x1 <= x0 or y1 <= y0:
        return np.zeros((0, 0), np.float32), bbox
    img = Image.new("L", (x1 - x0, y1 - y0), 0)
    d = ImageDraw.Draw(img)
    for poly in polys:
        pts = [(float(p[0] - x0), float(p[1] - y0)) for p in poly]
        if len(pts) >= 3:
            d.polygon(pts, fill=255)
    return np.asarray(img, dtype=np.float32) / 255.0, bbox


def mask_from_polys_alpha(polys, bbox, colors, w: int, h: int):
    """RGBA 遮罩:每个多边形带自己的颜色与 alpha(用于鳞片/金边等)。"""
    x0, y0, x1, y1 = bbox
    img = Image.new("RGBA", (x1 - x0, y1 - y0), (0, 0, 0, 0))
    d = ImageDraw.Draw(img, "RGBA")
    for poly, col in zip(polys, colors):
        pts = [(float(p[0] - x0), float(p[1] - y0)) for p in poly]
        if len(pts) >= 3:
            d.polygon(pts, fill=(int(col[0] * 255), int(col[1] * 255), int(col[2] * 255),
                                int(col[3] * 255)))
    arr = np.asarray(img, dtype=np.float32) / 255.0
    return arr[..., :3], arr[..., 3], bbox


# ---------------------------------------------------------------- 墨的质感


def ink_alpha(mask: np.ndarray, bank: NoiseBank, seed: int = 0, *,
              tone: float = 0.34, dry: float = 0.0, bleed: float = 0.0,
              edge: float = 0.0, streak_dir=(1.0, 0.0), streak_scale=(1.0, 26.0),
              res_div: int = 3) -> np.ndarray:
    """把几何遮罩变成有墨韵的 alpha。

    tone  : 大块浓淡(墨分五色)
    dry  : 飞白强度(沿 streak_dir 的干笔擦痕)
    bleed: 洇墨晕边强度
    edge : 积墨(边缘加深)
    """
    h, w = mask.shape
    if h == 0 or w == 0:
        return mask
    a = mask.astype(np.float32)

    # --- 墨分五色:低频浓淡
    if tone > 0:
        sh, sw = max(2, h // res_div), max(2, w // res_div)
        yy, xx = np.mgrid[0:sh, 0:sw].astype(np.float32)
        nx = xx / max(sw, 1) * 5.0
        ny = yy / max(sh, 1) * 5.0
        n = bank.fbm(nx, ny, octaves=4, idx=seed % 7)
        n = np.asarray(zoom(n, (h / sh, w / sw), order=1), dtype=np.float32)
        n = n[:h, :w]
        if n.shape != (h, w):
            n = np.resize(n, (h, w))
        a = a * (1.0 - tone * 0.5 + tone * n)
    else:
        n = None

    # --- 积墨:边缘加深
    if edge > 0:
        er = gaussian_filter(a, 1.4, mode="nearest")
        rim = np.clip(a - er, 0, 1)
        a = np.clip(a + edge * rim * 1.6, 0, 1)

    # --- 洇墨:向外晕开
    if bleed > 0:
        blur = gaussian_filter(a, max(1.2, min(h, w) * 0.012), mode="nearest")
        halo = np.clip(blur - a, 0, 1)
        a = np.clip(a + bleed * 1.35 * halo, 0, 1)

    # --- 飞白:沿方向的干擦
    if dry > 0:
        sh, sw = max(2, h // 2), max(2, w // 2)
        yy, xx = np.mgrid[0:sh, 0:sw].astype(np.float32)
        dx, dy = streak_dir
        sx = (xx * dx + yy * dy) / max(sw, 1) * streak_scale[0] * 6.0
        sy = (-xx * dy + yy * dx) / max(sw, 1) * streak_scale[1] * 6.0
        s = bank.fbm(sx, sy, octaves=3, idx=(seed + 11) % 7)
        s = np.asarray(zoom(s, (h / sh, w / sw), order=1), dtype=np.float32)
        if s.shape != (h, w):
            s = np.resize(s, (h, w))
        thr = 0.52 + 0.18 * dry
        gaps = np.clip((s - thr) * 3.2, 0, 1)
        a = a * (1.0 - dry * gaps)

    return np.clip(a, 0.0, 1.0)


def soft_glow(mask: np.ndarray, radius: float, gain: float = 1.0) -> np.ndarray:
    """光晕(金色眼睛/朱砂日)。"""
    g = gaussian_filter(mask.astype(np.float32), radius, mode="nearest")
    return np.clip(g * gain, 0, 1)


def resample(arr: np.ndarray, out_h: int, out_w: int, order: int = 1) -> np.ndarray:
    """高质量重采样(双三次=3)。"""
    if arr.shape[0] == out_h and arr.shape[1] == out_w:
        return arr
    zoom_f = (out_h / arr.shape[0], out_w / arr.shape[1])
    return zoom(arr, zoom_f, order=order)


def blur(arr: np.ndarray, radius: float) -> np.ndarray:
    return gaussian_filter(arr.astype(np.float32), radius, mode="nearest")


def sample_field(field: np.ndarray, ys: np.ndarray, xs: np.ndarray, order: int = 1) -> np.ndarray:
    """在归一化坐标上采样场。"""
    h, w = field.shape[:2]
    coords = np.stack([ys / max(h - 1, 1) * (field.shape[0] - 1),
                       xs / max(w - 1, 1) * (field.shape[1] - 1)])
    return map_coordinates(field, coords, order=order, mode="nearest")
