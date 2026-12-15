"""程序化中国龙。

身体由三维脊线生成(跟随头部的"引导式"运动模型),再投影到屏幕:
- 浓墨龙身 + 黑金鳞片 + 金边流光
- 鹿角状龙角、黑色鬃毛、金色龙须、獠牙、龙爪
- 头部/附件全部为手工矢量几何(局部坐标),逐帧程序化绘制
"""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw
from scipy.interpolate import CubicSpline

from .camera import Camera3D
from .ink import (Canvas, bezier_cubic, bezier_quad, catmull_rom, ink_alpha,
                  mask_from_polys, mask_from_polys_alpha, normals_of, soft_glow,
                  stroke_poly)
from .palette import GOLD, GOLD_BRIGHT, GOLD_DEEP, INK, INK_SOFT, MIST

# ---------------------------------------------------------------- 尺度常量
BODY_RADIUS = 98.0        # 龙身半宽(世界单位)
BODY_LENGTH = 3000.0      # 脊线总长(世界单位)
HEAD_LENGTH = 560.0       # 头部长度
LIGHT_TO = np.array([-0.42, -0.90], dtype=np.float32)  # 屏幕空间:光来自左上


# ---------------------------------------------------------------- 局部几何
# 头部轮廓(局部坐标:x 向前 0..1,y 向下为正,负值为上)
HEAD_SKULL = [
    (1.00, -0.02), (0.92, -0.085), (0.80, -0.135), (0.66, -0.172), (0.54, -0.192),
    (0.44, -0.202), (0.34, -0.192), (0.24, -0.172), (0.15, -0.132), (0.08, -0.062),
    (0.045, 0.02), (0.05, 0.085), (0.10, 0.115), (0.28, 0.125), (0.52, 0.13),
    (0.74, 0.12), (0.92, 0.075),
]
JAW_HINGE = np.array([0.055, 0.095], dtype=np.float32)
JAW = [
    (0.05, 0.10), (0.10, 0.205), (0.22, 0.272), (0.40, 0.288), (0.60, 0.262),
    (0.78, 0.200), (0.93, 0.108), (0.98, 0.028), (0.88, 0.085), (0.62, 0.115),
    (0.34, 0.115), (0.14, 0.110),
]
MOUTH_INNER = [
    (0.10, 0.105), (0.34, 0.115), (0.62, 0.115), (0.86, 0.095), (0.94, 0.075),
    (0.80, 0.185), (0.60, 0.250), (0.40, 0.275), (0.22, 0.258), (0.11, 0.195),
]
HORN_MAIN = [(0.30, -0.175), (0.22, -0.34), (0.10, -0.46), (-0.06, -0.545),
              (-0.24, -0.585)]
HORN_BRANCH = [(0.19, -0.32), (0.05, -0.42), (-0.10, -0.485), (-0.26, -0.50)]
HORN_BACK = [(0.12, -0.16), (0.00, -0.28), (-0.14, -0.37), (-0.30, -0.42)]
BROW = [(0.27, -0.075), (0.36, -0.125), (0.48, -0.145), (0.58, -0.135)]
EYE_CENTER = np.array([0.455, -0.045], dtype=np.float32)
EYE_HALF = (0.075, 0.040)
NOSTRIL = np.array([0.855, -0.015], dtype=np.float32)


def rotate_pts(pts, ang: float, pivot) -> np.ndarray:
    p = np.asarray(pts, dtype=np.float32)
    q = np.asarray(pivot, dtype=np.float32)
    c, s = np.cos(ang), np.sin(ang)
    r = p - q
    out = np.stack([r[:, 0] * c - r[:, 1] * s, r[:, 0] * s + r[:, 1] * c], axis=1)
    return out + q


def smooth_path(ctrl, n: int = 40) -> np.ndarray:
    return catmull_rom(np.asarray(ctrl, dtype=np.float32), n_per_seg=max(2, n // max(len(ctrl) - 1, 1)))


# ---------------------------------------------------------------- 脊线
def radius_profile(s: np.ndarray) -> np.ndarray:
    knots_x = np.array([0.0, 0.04, 0.10, 0.20, 0.38, 0.58, 0.78, 0.90, 0.97, 1.0])
    knots_y = np.array([0.60, 0.66, 0.92, 1.02, 1.05, 1.00, 0.80, 0.52, 0.22, 0.02])
    return np.interp(s, knots_x, knots_y)


def wave_env(s: np.ndarray) -> np.ndarray:
    """行波包络:头颈起伏大,中段柔和,尾部甩鞭。"""
    env = 0.30 + 0.70 * np.sin(np.pi * np.clip(s, 0, 1) ** 0.8)
    env += 0.55 * np.exp(-((s - 0.93) / 0.10) ** 2)
    return env


class DragonRig:
    """一帧龙的全部几何数据。"""

    def __init__(self, pts3: np.ndarray, radius: np.ndarray, s: np.ndarray,
                 head_scale: float, mouth: float, face_dir: float,
                 outward_center=None):
        self.pts3 = pts3
        self.radius = radius
        self.s = s
        self.head_scale = head_scale
        self.mouth = mouth
        self.face_dir = face_dir   # -1 左向, 1 右向
        self.outward_center = outward_center  # 法向朝外的参考点(盘旋用)


def build_rig(path: CubicSpline, t: float, *, lag: float = 3.0, samples: int = 190,
              wave_amp: float = 0.0, wave_k: float = 1.35, wave_f: float = 1.5,
              radius_scale: float = 1.0, head_scale: float = 1.0,
              mouth: float = 0.0) -> DragonRig:
    """沿时间回溯头部轨迹得到身体,再叠加行波。"""
    s = np.linspace(0.0, 1.0, samples, dtype=np.float32)
    ts = t - s * lag
    pts = np.asarray(path(ts), dtype=np.float32)
    # 平滑
    if len(pts) > 4:
        pts = catmull_rom(pts, n_per_seg=2)[:samples]

    if wave_amp > 0:
        tang = np.gradient(pts, axis=0)
        ln = np.linalg.norm(tang, axis=1, keepdims=True)
        ln[ln < 1e-6] = 1.0
        tang = tang / ln
        up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        perp = up - tang * (tang @ up)[:, None]
        pn = np.linalg.norm(perp, axis=1, keepdims=True)
        pn[pn < 1e-6] = 1.0
        perp = perp / pn
        phase = 2.0 * np.pi * wave_k * s - wave_f * t
        offset = (wave_amp * wave_env(s) * np.sin(phase))[:, None]
        pts = pts + perp * offset

    rad = radius_profile(s) * BODY_RADIUS * radius_scale
    return DragonRig(pts, rad, s, head_scale, mouth, 1.0)


# ---------------------------------------------------------------- 绘制
class DragonRender:
    """把 DragonRig 画到画布。"""

    def __init__(self, canvas: Canvas, cam: Camera3D, bank, rig: DragonRig,
                 time: float = 0.0, mode: str = "normal", reveal: float = 1.0,
                 brush: float = 0.0):
        self.canvas = canvas
        self.cam = cam
        self.bank = bank
        self.rig = rig
        self.time = time
        self.mode = mode
        self.reveal = reveal
        self.brush = brush

    # ------------------------------------------------------------ 投影
    def project(self):
        screen, depth = self.cam.project(self.rig.pts3)
        f = self.cam.focal
        widths = self.rig.radius * f / np.maximum(depth, 1e-3)
        return screen, depths_to_widths(depth, widths), depth

    # ------------------------------------------------------------ 主体
    def draw(self):
        screen, widths, depth = self.project()
        self.screen = screen
        self.widths = widths
        nrm = normals_of(screen)
        if getattr(self.rig, "outward_center", None) is not None:
            c = self.cam.project(np.asarray(self.rig.outward_center,
                                            dtype=np.float32)[None, :])[0]
            flip = np.sum((screen - c) * nrm, axis=1) < 0
            nrm = nrm.copy()
            nrm[flip] *= -1.0
        self.nrm = nrm
        _draw_body(self, screen, widths, nrm)
        _draw_dorsal_fin(self, screen, widths, nrm)
        if self.mode != "brush":
            _draw_scales(self, screen, widths, nrm)
        _draw_rim(self, screen, widths, nrm)
        _draw_head(self, screen, widths, nrm)
        _draw_legs(self, screen, widths, nrm)


def depths_to_widths(depth, widths):
    return widths


def _draw_body(self: DragonRender, screen, widths, nrm):
    """龙身:沿脊线的四边形并集,带墨韵晕边。"""
    polys = []
    n = len(screen)
    for i in range(n - 1):
        p0, p1 = screen[i], screen[i + 1]
        w0, w1 = widths[i], widths[i + 1]
        q = [p0 + nrm[i] * w0, p1 + nrm[i + 1] * w1,
             p1 - nrm[i + 1] * w1, p0 - nrm[i] * w0]
        polys.append(q)
    mask, bbox = mask_from_polys(self.canvas.w, self.canvas.h, polys)
    if mask.size == 0:
        return
    a = ink_alpha(mask, self.bank, seed=3, tone=0.30, bleed=0.55, edge=0.35,
                  dry=0.22 * self.brush, streak_dir=(1.0, 0.0),
                  streak_scale=(1.0, 22.0), res_div=3)
    self.canvas.composite(INK, a * 0.97, bbox)
    # 墨色深浅:腹侧更黑,背侧略淡
    a2 = ink_alpha(mask, self.bank, seed=9, tone=0.5, bleed=0.0, res_div=4)
    self.canvas.composite(INK_SOFT, np.clip(a2 - 0.55, 0, 1) * 0.35, bbox)


def _draw_dorsal_fin(self: DragonRender, screen, widths, nrm):
    """背鳍:沿脊背的一列锯齿状墨刺(向后倾斜)。"""
    polys = []
    n = len(screen)
    step = 5
    for i in range(2, n - 3, step):
        s = self.rig.s[i]
        h = widths[i] * (0.95 + 0.55 * np.sin(s * 11.0 + 0.6))
        base = screen[i]
        tang = screen[i + 1] - screen[i]
        tip = base + nrm[i] * (widths[i] + h) - tang * 0.35
        polys.append([base - nrm[i] * widths[i] * 0.30, tip,
                      base + nrm[i] * widths[i] * 0.55])
    if not polys:
        return
    mask, bbox = mask_from_polys(self.canvas.w, self.canvas.h, polys)
    a = ink_alpha(mask, self.bank, seed=5, tone=0.3, bleed=0.35, edge=0.25)
    self.canvas.composite(INK, a * 0.88, bbox)


def _draw_scales(self: DragonRender, screen, widths, nrm):
    """黑金鳞片:逐片浮现,受光侧泛金。"""
    rows = (-0.78, -0.42, 0.0, 0.42, 0.78)
    cols = np.arange(0.010, 0.995, 0.021)
    shape = np.array([(0.52, -0.52), (0.20, -0.46), (-0.14, -0.30), (-0.30, -0.10),
                      (-0.30, 0.10), (-0.14, 0.30), (0.20, 0.46), (0.52, 0.52)],
                     dtype=np.float32)
    polys, cols_rgb = [], []
    n = len(screen)
    for ci, sc in enumerate(cols):
        idx = int(sc * (n - 1))
        p = screen[idx]
        t = screen[min(idx + 1, n - 1)] - screen[max(idx - 1, 0)]
        ln = np.linalg.norm(t)
        if ln < 1e-6:
            continue
        t = t / ln
        nv = np.array([-t[1], t[0]], dtype=np.float32)
        for ri, rv in enumerate(rows):
            stagger = 0.5 if ri % 2 else 0.0
            cc = min(0.999, sc + stagger * 0.030)
            idx2 = int(cc * (n - 1))
            p = screen[idx2]
            t = screen[min(idx2 + 1, n - 1)] - screen[max(idx2 - 1, 0)]
            ln = np.linalg.norm(t)
            if ln < 1e-6:
                continue
            t = t / ln
            nv = np.array([-t[1], t[0]], dtype=np.float32)
            w = widths[idx2]
            size = w * 0.44
            centre = p + nv * (rv * w * 0.92)
            pts = centre[None, :] + (shape[:, 0:1] * t[None, :] + shape[:, 1:2] * nv[None, :]) * size
            # 逐片浮现:沿身体方向的时间波
            phase = self.time - sc * 1.35
            rev = np.clip((phase - 0.0) * 2.2, 0, 1) * self.reveal
            if rev <= 0.01:
                continue
            light = float(np.clip(np.dot(nv * (1 if rv < 0 else -1), LIGHT_TO) * 1.3, 0, 1))
            gold = light * 0.9
            base = INK_SOFT * 0.75
            col = base * (1 - gold * 0.5) + GOLD_DEEP * (gold * 0.5)
            alpha = float(0.26 * rev * (0.50 + 0.50 * (1 - abs(rv))))
            polys.append(pts)
            cols_rgb.append((float(col[0]), float(col[1]), float(col[2]), alpha))
    if not polys:
        return
    xs = [p[:, 0] for p in polys]
    ys = [p[:, 1] for p in polys]
    x0 = max(0, int(min(v.min() for v in xs)) - 3)
    y0 = max(0, int(min(v.min() for v in ys)) - 3)
    x1 = min(self.canvas.w, int(max(v.max() for v in xs)) + 4)
    y1 = min(self.canvas.h, int(max(v.max() for v in ys)) + 4)
    if x1 - x0 < 3 or y1 - y0 < 3:
        return
    rgb, alpha, bbox = mask_from_polys_alpha(polys, (x0, y0, x1, y1), cols_rgb,
                                              self.canvas.w, self.canvas.h)
    # 金边高光:在受光鳞片上叠一层细金
    self.canvas.composite_over(rgb, alpha * 0.85, bbox)


def _draw_rim(self: DragonRender, screen, widths, nrm):
    """背光金边:沿身体受光一侧的细金线。"""
    polys, cols = [], []
    n = len(screen)
    for i in range(n - 1):
        n0 = nrm[i]
        light = float(np.dot(n0, LIGHT_TO))
        if light <= 0.05:
            continue
        rim = max(1.2, widths[i] * 0.055)
        a0 = widths[i] * light * 0.85
        a1 = widths[i + 1] * light * 0.85
        q = [screen[i] + n0 * widths[i], screen[i + 1] + nrm[i + 1] * widths[i + 1],
             screen[i + 1] + nrm[i + 1] * (widths[i + 1] - rim),
             screen[i] + n0 * (widths[i] - rim)]
        polys.append(q)
        cols.append((float(GOLD[0]), float(GOLD[1]), float(GOLD[2]), float(a0)))
    if not polys:
        return
    xs = [p for poly in polys for p in poly]
    x0 = max(0, int(min(p[0] for p in xs)) - 2)
    y0 = max(0, int(min(p[1] for p in xs)) - 2)
    x1 = min(self.canvas.w, int(max(p[0] for p in xs)) + 3)
    y1 = min(self.canvas.h, int(max(p[1] for p in xs)) + 3)
    if x1 - x0 < 2 or y1 - y0 < 2:
        return
    rgb, alpha, bbox = mask_from_polys_alpha(polys, (x0, y0, x1, y1), cols,
                                              self.canvas.w, self.canvas.h)
    self.canvas.composite_over(rgb, alpha * 0.8, bbox)


# ---------------------------------------------------------------- 头部
def _draw_head(self: DragonRender, screen, widths, nrm):
    idx = 0
    hp = screen[idx]
    t = screen[1] - screen[0]
    ln = np.linalg.norm(t)
    if ln < 1e-6:
        return
    d = t / ln
    depth = float(np.linalg.norm(self.rig.pts3[idx] - self.cam.pos))
    scale = HEAD_LENGTH * self.rig.head_scale * self.cam.focal / max(depth, 1e-3)
    ex = d * scale
    ey = np.array([-d[1], d[0]], dtype=np.float32) * scale

    def L(pts):
        p = np.asarray(pts, dtype=np.float32)
        return hp[None, :] + p[:, 0:1] * ex[None, :] + p[:, 1:2] * ey[None, :]

    W = scale  # 局部 1 单位对应的像素
    time = self.time

    # ---- 鬃毛(向后飘动,带惯性与延迟)
    mane_polys = []
    for i in range(9):
        u = i / 8.0
        bx = 0.13 - 0.09 * u
        by = -0.170 + 0.120 * u
        length = 0.30 + 0.42 * np.sin(np.pi * (0.25 + 0.75 * u))
        lag = 0.14 * u
        pts = []
        for k in range(18):
            f = k / 17.0
            px = bx - length * f * (1.0 + 0.07 * np.sin(time * 1.7 - f * 4.0 - lag * 6.0))
            py = by + 0.07 * np.sin(f * 2.4 + 0.4) * (0.4 + u) \
                + 0.16 * f * f * (0.5 + 0.6 * u) \
                + 0.045 * np.sin(time * 2.3 - f * 5.0 - lag * 6.0)
            pts.append((px, py))
        pts = np.asarray(pts, dtype=np.float32)
        widths = (np.linspace(0.040 * (0.5 + 0.8 * (1 - u)), 0.003, len(pts))
                  * W)
        mane_polys.append(stroke_poly(L(pts), widths))
    mask, bbox = mask_from_polys(self.canvas.w, self.canvas.h, mane_polys)
    a = ink_alpha(mask, self.bank, seed=8, tone=0.35, bleed=0.5, edge=0.2)
    self.canvas.composite(INK, a * 0.92, bbox)

    # ---- 龙角(画在鬃毛之上、头部之下,露出鹿角分叉)
    horn_polys = []
    for ctrl, w0, w1 in ((HORN_MAIN, 0.052, 0.008), (HORN_BRANCH, 0.030, 0.005),
                         (HORN_BACK, 0.034, 0.006)):
        pts = smooth_path(ctrl, 34)
        widths = np.linspace(w0, w1, len(pts)).astype(np.float32) * W
        widths = widths * (1.0 + 0.25 * np.sin(np.linspace(0, 3.0, len(pts))))
        horn_polys.append(stroke_poly(L(pts), widths))
    mask, bbox = mask_from_polys(self.canvas.w, self.canvas.h, horn_polys)
    a = ink_alpha(mask, self.bank, seed=6, tone=0.3, bleed=0.4, edge=0.45)
    self.canvas.composite(INK, a * 0.95, bbox)

    # ---- 龙头主体
    skull = np.asarray(HEAD_SKULL, dtype=np.float32)
    jaw = rotate_pts(np.asarray(JAW, dtype=np.float32), self.rig.mouth * 0.62, JAW_HINGE)
    head_polys = [L(skull)]
    if self.rig.mouth > 0.02:
        head_polys.append(L(rotate_pts(np.asarray(MOUTH_INNER, dtype=np.float32),
                                       self.rig.mouth * 0.62, JAW_HINGE)))
    head_polys.append(L(jaw))
    mask, bbox = mask_from_polys(self.canvas.w, self.canvas.h, head_polys)
    a = ink_alpha(mask, self.bank, seed=2, tone=0.26, bleed=0.5, edge=0.5)
    self.canvas.composite(INK, a * 0.97, bbox)

    # ---- 面部金色纹饰(细金线)
    face_polys, face_cols = [], []
    for ctrl in ([[0.62, 0.02], [0.72, -0.02], [0.80, 0.0]],
                 [[0.50, 0.05], [0.60, 0.04], [0.68, 0.02]],
                 [[0.30, 0.04], [0.38, 0.06], [0.44, 0.05]]):
        pts = smooth_path(ctrl, 20)
        widths = np.linspace(0.012, 0.004, len(pts)) * W
        face_polys.append(stroke_poly(L(pts), widths))
        face_cols.append((float(GOLD[0]), float(GOLD[1]), float(GOLD[2]), 0.75))
    if face_polys:
        xs = [p for poly in face_polys for p in poly]
        x0 = max(0, int(min(p[0] for p in xs)) - 2)
        y0 = max(0, int(min(p[1] for p in xs)) - 2)
        x1 = min(self.canvas.w, int(max(p[0] for p in xs)) + 3)
        y1 = min(self.canvas.h, int(max(p[1] for p in xs)) + 3)
        if x1 - x0 > 2 and y1 - y0 > 2:
            rgb, alpha, bbox = mask_from_polys_alpha(face_polys, (x0, y0, x1, y1),
                                                      face_cols, self.canvas.w, self.canvas.h)
            self.canvas.composite_over(rgb, alpha * 0.8, bbox)

    # ---- 眉骨(苍劲的一笔)
    brow = smooth_path(BROW, 26)
    bw = np.linspace(0.030, 0.016, len(brow)) * W
    brow_poly = stroke_poly(L(brow), bw)
    mask, bbox = mask_from_polys(self.canvas.w, self.canvas.h, [brow_poly])
    a = ink_alpha(mask, self.bank, seed=4, tone=0.2, bleed=0.35, edge=0.4)
    self.canvas.composite(INK, a * 0.9, bbox)

    # ---- 龙眼:金瞳 + 高光 + 辉光
    ec = L([EYE_CENTER])[0]
    ang = np.arctan2(d[1], d[0])
    rx = EYE_HALF[0] * W
    ry = EYE_HALF[1] * W
    # 全部在眼部局部小图上计算(避免全画布高斯模糊)
    rad = max(2.0, W * 0.075)
    pad = int(rad * 3.2) + 4
    x0 = max(0, int(ec[0] - rx * 2.2) - pad)
    x1 = min(self.canvas.w, int(ec[0] + rx * 2.2) + pad + 1)
    y0 = max(0, int(ec[1] - ry * 3.0) - pad)
    y1 = min(self.canvas.h, int(ec[1] + ry * 3.0) + pad + 1)
    if x1 > x0 and y1 > y0:
        eye_mask = np.zeros((y1 - y0, x1 - x0), dtype=np.float32)
        img = Image.new("L", (x1 - x0, y1 - y0), 0)
        dr = ImageDraw.Draw(img)
        c, sn = np.cos(ang), np.sin(ang)
        pts = []
        for k in range(24):
            a2 = k / 24 * 2 * np.pi
            lx, ly = np.cos(a2) * rx, np.sin(a2) * ry
            pts.append((ec[0] - x0 + lx * c - ly * sn, ec[1] - y0 + lx * sn + ly * c))
        dr.polygon(pts, fill=255)
        eye_mask = np.asarray(img, np.float32) / 255.0
        glow = soft_glow(eye_mask, rad, 1.0)
        self.canvas.composite(GOLD, np.clip(glow * 0.55, 0, 1), (x0, y0, x1, y1))
        # 虹膜
        iris_r = min(rx, ry) * 0.95
        ii = Image.new("L", (x1 - x0, y1 - y0), 0)
        di = ImageDraw.Draw(ii)
        di.ellipse([ec[0] - x0 - iris_r, ec[1] - y0 - iris_r,
                    ec[0] - x0 + iris_r, ec[1] - y0 + iris_r], fill=255)
        ir = np.asarray(ii, np.float32) / 255.0
        self.canvas.composite(GOLD_BRIGHT, ir * 0.95, (x0, y0, x1, y1))
        # 瞳孔
        pr = iris_r * 0.36
        pp = Image.new("L", (x1 - x0, y1 - y0), 0)
        dp = ImageDraw.Draw(pp)
        dp.ellipse([ec[0] - x0 - pr, ec[1] - y0 - pr, ec[0] - x0 + pr, ec[1] - y0 + pr],
                   fill=255)
        pupil = np.asarray(pp, np.float32) / 255.0
        self.canvas.composite(INK, pupil, (x0, y0, x1, y1))

    # ---- 鼻孔
    nc = L([NOSTRIL])[0]
    nr = max(1.0, W * 0.022)
    nx0 = max(0, int(nc[0] - nr * 2)); nx1 = min(self.canvas.w, int(nc[0] + nr * 2) + 1)
    ny0 = max(0, int(nc[1] - nr * 2)); ny1 = min(self.canvas.h, int(nc[1] + nr * 2) + 1)
    if nx1 > nx0 and ny1 > ny0:
        img = Image.new("L", (nx1 - nx0, ny1 - ny0), 0)
        dr = ImageDraw.Draw(img)
        dr.ellipse([nc[0] - nx0 - nr, nc[1] - ny0 - nr * 0.75,
                    nc[0] - nx0 + nr, nc[1] - ny0 + nr * 0.75], fill=255)
        nm = np.asarray(img, np.float32) / 255.0
        self.canvas.composite(INK, nm * 0.8, (nx0, ny0, nx1, ny1))

    # ---- 獠牙(上下各两枚)
    fang_polys = []
    for fx in (0.60, 0.72):
        fang_polys.append([L([(fx, 0.105)])[0], L([(fx - 0.028, 0.105)])[0],
                           L([(fx - 0.014, 0.175)])[0]])
    if self.rig.mouth > 0.05:
        for fx in (0.42, 0.55):
            base = rotate_pts(np.array([[fx, 0.21]]), self.rig.mouth * 0.62, JAW_HINGE)
            tip = rotate_pts(np.array([[fx - 0.02, 0.13]]), self.rig.mouth * 0.62, JAW_HINGE)
            base2 = rotate_pts(np.array([[fx + 0.028, 0.21]]), self.rig.mouth * 0.62, JAW_HINGE)
            fang_polys.append([L(base)[0], L(base2)[0], L(tip)[0]])
    if fang_polys:
        mask, bbox = mask_from_polys(self.canvas.w, self.canvas.h, fang_polys)
        a = ink_alpha(mask, self.bank, seed=7, tone=0.15, bleed=0.25, edge=0.3)
        self.canvas.composite(INK, a * 0.95, bbox)
        # 獠牙金属感:尖端泛金
        self.canvas.composite(GOLD_DEEP, np.clip(a - 0.55, 0, 1) * 0.5, bbox)

    # ---- 金色龙须(随气流飘动)
    whisker_polys, whisker_cols = [], []
    for ctrl, w0 in (([[0.86, 0.02], [0.60, -0.10], [0.18, -0.20], [-0.30, -0.18],
                       [-0.72, -0.34], [-1.05, -0.22]], 0.022),
                     ([[0.28, 0.16], [0.00, 0.30], [-0.45, 0.44], [-0.90, 0.40],
                       [-1.20, 0.58]], 0.018),
                     ([[0.64, 0.08], [0.34, 0.20], [-0.15, 0.26], [-0.62, 0.20]], 0.013)):
        pts = smooth_path(ctrl, 40)
        # 气流飘动
        ph = np.linspace(0, 1, len(pts))
        pts = pts.copy()
        pts[:, 0] += 0.10 * np.sin(ph * 5.0 + time * 2.2)
        pts[:, 1] += 0.09 * np.sin(ph * 3.4 + time * 1.7 + 1.0)
        widths = np.linspace(w0, 0.0025, len(pts)) * W
        whisker_polys.append(stroke_poly(L(pts), widths))
        whisker_cols.append((float(GOLD[0]), float(GOLD[1]), float(GOLD[2]), 0.85))
    xs = [p for poly in whisker_polys for p in poly]
    x0 = max(0, int(min(p[0] for p in xs)) - 2)
    y0 = max(0, int(min(p[1] for p in xs)) - 2)
    x1 = min(self.canvas.w, int(max(p[0] for p in xs)) + 3)
    y1 = min(self.canvas.h, int(max(p[1] for p in xs)) + 3)
    if x1 - x0 > 2 and y1 - y0 > 2:
        rgb, alpha, bbox = mask_from_polys_alpha(whisker_polys, (x0, y0, x1, y1),
                                                  whisker_cols, self.canvas.w, self.canvas.h)
        self.canvas.composite_over(rgb, alpha * 0.9, bbox)

    # ---- 颌下龙须(黑)
    beard_polys = []
    for i in range(5):
        u = i / 4.0
        ctrl = [[0.12 + 0.06 * u, 0.14], [0.02 - 0.10 * u, 0.30],
                [-0.30 - 0.14 * u, 0.40 + 0.06 * np.sin(time * 1.9 + u * 2.0)],
                [-0.95 - 0.20 * u, 0.34 + 0.10 * np.sin(time * 2.4 + u)]]
        pts = smooth_path(ctrl, 30)
        widths = np.linspace(0.022 * (1 - 0.4 * u), 0.002, len(pts)) * W
        beard_polys.append(stroke_poly(L(pts), widths))
    mask, bbox = mask_from_polys(self.canvas.w, self.canvas.h, beard_polys)
    a = ink_alpha(mask, self.bank, seed=11, tone=0.3, bleed=0.45, edge=0.2)
    self.canvas.composite(INK, a * 0.9, bbox)


# ---------------------------------------------------------------- 腿爪
def _draw_legs(self: DragonRender, screen, widths, nrm):
    """四肢:飞行时向后收拢,带关节与利爪。"""
    attach = (0.085, 0.145, 0.40, 0.46)
    polys = []
    for li, s in enumerate(attach):
        idx = int(s * (len(screen) - 1))
        p = screen[idx]
        t = screen[min(idx + 1, len(screen) - 1)] - screen[max(idx - 1, 0)]
        ln = np.linalg.norm(t)
        if ln < 1e-6:
            continue
        t = t / ln
        nv = np.array([-t[1], t[0]], dtype=np.float32)
        down = nv if nv[1] > 0 else -nv
        body_w = widths[idx]
        swing = np.sin(self.time * 2.4 + li * 1.7) * 0.22
        back = -t
        hip = p + down * body_w * 0.55
        knee = hip + (down * 1.0 + back * (0.35 + swing)) * body_w * 1.15
        wrist = knee + (down * 0.35 + back * (0.85 - swing * 0.4)) * body_w * 1.05
        upper_w = np.linspace(body_w * 0.42, body_w * 0.30, 8)
        lower_w = np.linspace(body_w * 0.30, body_w * 0.17, 8)
        polys.append(stroke_poly(np.array([hip, (hip + knee) / 2, knee], np.float32), upper_w))
        polys.append(stroke_poly(np.array([knee, (knee + wrist) / 2, wrist], np.float32), lower_w))
        # 三爪
        for ci in range(3):
            ang = (-0.55 + 0.55 * ci) + swing * 0.5
            d = np.array([np.cos(ang), np.sin(ang)], np.float32)
            d = d * 0.55 + down * 0.45 + back * 0.25
            d = d / (np.linalg.norm(d) + 1e-6)
            clen = body_w * (1.05 - 0.16 * abs(ci - 1))
            tip = wrist + d * clen
            mid = wrist + d * clen * 0.55 + (back * 0.06)
            polys.append(stroke_poly(np.array([wrist, mid, tip], np.float32),
                                     np.linspace(body_w * 0.16, 0.012, 6)))
    if not polys:
        return
    mask, bbox = mask_from_polys(self.canvas.w, self.canvas.h, polys)
    a = ink_alpha(mask, self.bank, seed=13, tone=0.28, bleed=0.4, edge=0.45)
    self.canvas.composite(INK, a * 0.94, bbox)
