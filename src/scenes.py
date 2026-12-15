"""九幕分镜编排。

每一幕按时间线渲染:宣纸底 → 远山/云雾 → 墨迹/粒子 → 龙 → 前景 → 调色。
渲染是"纯函数"(除预计算的墨流体场外),可多进程并行。
"""
from __future__ import annotations

import os

import numpy as np
from PIL import Image, ImageDraw
from scipy.interpolate import CubicSpline

from . import calligraphy as cal
from .camera import Camera, Camera3D, CameraTrack, CameraTrack3D
from .clouds import CloudLayer, render_cloud_layer, render_cloud_sea, render_wipe_cloud
from .config import ACTS, SEED
from .dragon import DragonRender, build_rig
from .ink import (Canvas, bezier_cubic, bezier_quad, catmull_rom, ink_alpha,
                  mask_from_polys, mask_from_polys_alpha, normals_of)
from .inkdiffusion import InkFluid
from .mountains import MountainLayer, render_layer, render_mist
from .noise import NoiseBank
from .palette import (CINNABAR, GOLD, GOLD_BRIGHT, INK, INK_SOFT, MIST, PAPER)
from .particles import DustEmitter, DustField

# ---------------------------------------------------------------- 龙的飞行轨迹
# (时间, x, y, z) 世界坐标:x 右,y 上,z 朝向观察者
HEAD_PATH_KEYS = [
    (0.00, -6200, -1100, 1000),
    (1.20, -5000, -900, 900),
    (2.40, -3900, -620, 800),
    (3.40, -2900, -380, 720),
    (4.20, -2050, -220, 640),
    (4.80, -1500, -120, 560),
    (5.30, -1180, 60, 520),
    (5.90, -700, 270, 470),
    (6.50, -120, 470, 430),
    (7.10, 520, 620, 400),
    (7.70, 1150, 700, 390),
    (8.40, 1750, 720, 430),
    (9.00, 2250, 680, 520),
    (9.40, 2300, 590, 220),
    (10.00, 1900, 500, -420),
    (10.60, 1350, 420, -950),
    (11.20, 700, 340, -1500),
    (11.80, 150, 280, -2050),
    (12.30, -320, 240, -2450),
    (12.80, -900, 190, -2700),
    (13.30, -1400, 140, -2820),
    (13.80, -1750, 90, -2850),
]
# 第八幕:龙盘旋成圆(圆心在 (0, 260, -1500),半径 420,顺时针)
CIRCLE_CENTER = np.array([0.0, 260.0, -1500.0], dtype=np.float32)
CIRCLE_RADIUS = 400.0
CIRCLE_T0 = 13.80
CIRCLE_T1 = 16.90
CIRCLE_TILT = 190.0


def circle_point(theta: float, tilt_phase: float = 0.0) -> np.ndarray:
    """圆上一点(带轻微的 z 倾斜,形成立体盘旋)。"""
    x = CIRCLE_CENTER[0] + CIRCLE_RADIUS * np.cos(theta)
    y = CIRCLE_CENTER[1] + CIRCLE_RADIUS * np.sin(theta)
    z = CIRCLE_CENTER[2] + CIRCLE_TILT * np.sin(2.0 * theta + tilt_phase)
    return np.array([x, y, z], dtype=np.float32)


def circle_theta(t: float) -> float:
    """13.8s 起顺时针转一整圈。"""
    f = np.clip((t - CIRCLE_T0) / (CIRCLE_T1 - CIRCLE_T0), 0.0, 1.0)
    return np.deg2rad(225.0) - f * 2.0 * np.pi


def make_head_path():
    ts = np.array([k[0] for k in HEAD_PATH_KEYS], dtype=np.float64)
    pts = np.array([[k[1], k[2], k[3]] for k in HEAD_PATH_KEYS], dtype=np.float64)
    spline = CubicSpline(ts, pts, axis=0, bc_type="natural")
    return spline


# ---------------------------------------------------------------- 场景
class Scene:
    """整部影片的场景状态。"""

    def __init__(self, w: int, h: int, quality: str = "final"):
        self.w = w
        self.h = h
        self.quality = quality
        self.bank = NoiseBank(SEED)
        self.path = make_head_path()
        self.dust = DustField()
        self._build_dust()
        self._fluid_cache = None
        self._paper = None

    # ---------------------------------------------------------- 尘雾发射器
    def _build_dust(self):
        """解析式尘雾发射器(与帧无关,保证并行渲染一致)。"""
        W, H = self.w, self.h
        d = self.dust
        d.add(DustEmitter(t0=1.20, t1=1.34, origin=(W * 0.5, H * 0.56),
                          spread=(W * 0.16, H * 0.07), radius=H * 0.05,
                          orbit=(0.5, 2.1), speed=(6, 58), life=2.6, kind=0,
                          size=0.9, count=64_000, seed=SEED + 1,
                          stagger=0.14, rise=52, swirl=1.0))
        d.add(DustEmitter(t0=4.72, t1=4.95, origin=(W * 0.40, H * 0.80),
                          spread=(W * 0.22, H * 0.04), radius=H * 0.03,
                          orbit=(0.4, 1.5), speed=(10, 62), life=3.2, kind=0,
                          size=1.05, count=40_000, seed=SEED + 2,
                          stagger=0.65, rise=125))
        d.add(DustEmitter(t0=10.45, t1=10.72, origin=(W * 0.5, H * 0.44),
                          spread=(W * 0.05, H * 0.05), radius=H * 0.02,
                          orbit=(1.1, 3.4), speed=(190, 540), life=1.9, kind=0,
                          size=1.0, count=30_000, seed=SEED + 3,
                          stagger=0.38))
        d.add(DustEmitter(t0=10.85, t1=11.10, origin=(W * 0.5, H * 0.44),
                          spread=(W * 0.04, H * 0.04), radius=H * 0.015,
                          orbit=(1.4, 3.8), speed=(120, 320), life=2.2, kind=1,
                          size=0.8, count=6_000, seed=SEED + 4, stagger=0.5))
        d.add(DustEmitter(t0=15.05, t1=15.35, origin=(W * 0.42, H * 0.62),
                          spread=(W * 0.10, H * 0.08), radius=H * 0.045,
                          orbit=(0.6, 2.0), speed=(10, 92), life=2.8, kind=0,
                          size=1.0, count=26_000, seed=SEED + 5,
                          stagger=0.75, rise=42))
        d.add(DustEmitter(t0=15.25, t1=15.55, origin=(W * 0.42, H * 0.62),
                          spread=(W * 0.08, H * 0.06), radius=H * 0.035,
                          orbit=(0.8, 2.4), speed=(16, 80), life=2.4, kind=1,
                          size=0.7, count=4_000, seed=SEED + 6, stagger=0.6))
        d.add(DustEmitter(t0=16.95, t1=17.70, origin=(W * 0.5, H * 0.5),
                          spread=(W * 0.34, H * 0.28), radius=W * 0.018,
                          orbit=(0.05, 0.26), speed=(2, 15), life=3.0, kind=0,
                          size=0.7, count=13_000, seed=SEED + 7, stagger=1.7))

    # ---------------------------------------------------------- 纸
    @property
    def paper(self):
        if self._paper is None:
            from .paper import load_or_build_paper
            cache = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                 "assets", "cache")
            self._paper = load_or_build_paper(self.w, self.h, SEED, cache)
        return self._paper

    # ---------------------------------------------------------- 流体缓存
    def fluid_states(self):
        """第二幕墨迹扩散的预计算序列(每 3 帧存一帧)。"""
        if self._fluid_cache is not None:
            return self._fluid_cache
        cache = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                             "assets", "cache", "fluid_act2.npz")
        if os.path.exists(cache):
            z = np.load(cache)
            self._fluid_cache = (z["states"], z["times"])
            return self._fluid_cache
        fluid = InkFluid(w=300, h=170, seed=SEED + 11)
        states = []
        times = []
        # 墨滴入水
        fluid.inject_blob(150, 96, 7.0, 1.0)
        fluid.inject_swirl(150, 96, 26.0, 6.0)
        for step in range(80):
            t = 1.2 + step * (1.8 / 80.0)
            fluid.step(1.0 / 60.0)
            fluid.inject_swirl(150, 96 + (step - 40) * 0.15, 30.0, 2.2)
            if step % 2 == 0:
                states.append(fluid.density.astype(np.float16))
                times.append(t)
        self._fluid_cache = (np.stack(states), np.array(times))
        os.makedirs(os.path.dirname(cache), exist_ok=True)
        np.savez_compressed(cache, states=self._fluid_cache[0], times=self._fluid_cache[1])
        return self._fluid_cache

    # ---------------------------------------------------------- 相机
    def cam2d(self, t: float) -> Camera:
        keys = [
            (0.00, 1.00, 0, 0),
            (2.20, 0.86, 0, -60),
            (3.00, 0.80, 0, -80),
            (4.80, 0.92, -120, -220),
            (6.20, 1.00, 260, -380),
            (7.70, 1.04, 620, -420),
            (9.20, 0.98, 380, -260),
            (12.30, 1.16, 60, -180),
            (13.80, 0.92, 0, -40),
            (16.90, 0.74, 0, 60),
            (20.00, 0.74, 0, 60),
        ]
        return CameraTrack(self.w, self.h, keys).at(t)

    def cam3d(self, t: float) -> Camera3D:
        keys = [
            (4.80, (-260, -140, -2050), (-1150, -60, 520), 44.0, 0.0),
            (6.20, (-60, -20, -1950), (-200, 380, 450), 42.0, 0.0),
            (7.70, (260, 170, -2100), (1050, 680, 400), 40.0, 0.0),
            (9.20, (300, 180, -2500), (1850, 660, 430), 38.0, 0.0),
            (10.60, (160, 80, -2700), (760, 400, -700), 36.0, 0.0),
            (12.30, (0, 30, -3000), (-260, 250, -2350), 40.0, 0.0),
            (13.10, (430, 60, -2950), (-1150, 180, -2700), 46.0, 0.0),
            (13.80, (0, 80, -2950), (-1800, 100, -2850), 44.0, 0.0),
            (14.35, (0, 250, -4100), (0, 260, -1500), 30.0, 0.0),
            (16.90, (0, 250, -4100), (0, 260, -1500), 30.0, 0.0),
            (20.00, (0, 250, -4100), (0, 260, -1500), 30.0, 0.0),
        ]
        return CameraTrack3D(self.w, self.h, keys).at(t)

    # ---------------------------------------------------------- 帧
    def render_frame(self, frame: int) -> np.ndarray:
        t = frame / 60.0
        canvas = Canvas(self.w, self.h)
        canvas.pix[:] = self.paper
        if t < ACTS["ink_world"][0]:
            self._act1(canvas, t)
        elif t < ACTS["mountains"][0]:
            self._act2(canvas, t)
        elif t < ACTS["dragon_rise"][0]:
            self._act3(canvas, t)
        elif t < ACTS["through_cloud"][0]:
            self._act4(canvas, t)
        elif t < ACTS["dragon_face"][0]:
            self._act5(canvas, t)
        elif t < ACTS["flyby"][0]:
            self._act6(canvas, t)
        elif t < ACTS["circle"][0]:
            self._act7(canvas, t)
        elif t < ACTS["seal"][0]:
            self._act8(canvas, t)
        else:
            self._act9(canvas, t)
        return self._grade(canvas)

    # ---------------------------------------------------------- 调色
    def _grade(self, canvas: Canvas) -> np.ndarray:
        pix = canvas.pix
        # 轻微的暖调与对比
        pix = np.clip(pix, 0, 1)
        lum = pix @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
        # 压暗阴影、提亮高光(电影感 S 曲线)
        pix = pix * (0.94 + 0.10 * lum[..., None] * (1.0 - lum[..., None]) * 4.0)
        warm = np.array([1.012, 1.0, 0.982], dtype=np.float32)
        pix = pix * warm[None, None, :]
        return np.clip(pix, 0, 1)

    # ============================================================ 第一幕
    def _act1(self, canvas: Canvas, t: float):
        W, H = self.w, self.h
        surface_y = H * 0.66
        # 水面(极淡的一层灰青,几乎是宣纸本身)
        ys = np.arange(H, dtype=np.float32)[:, None]
        water = np.clip((ys - surface_y) / (H * 0.30), 0, 1) ** 1.6
        water = np.repeat(water, W, axis=1)
        canvas.composite(np.array([0.60, 0.63, 0.64], np.float32), water * 0.055,
                         (0, 0, W, H))
        # 水面线:一笔淡墨,略有起伏
        nx = np.linspace(0, W, 400, dtype=np.float32)
        wob = (np.sin(nx * 0.004) * 2.2 + np.sin(nx * 0.011 + 1.3) * 1.1)
        line_pts = np.stack([nx, surface_y + wob], axis=1)
        lw = (0.8 + 1.6 * np.abs(np.sin(nx * 0.006 + 0.4)))
        poly = np.vstack([line_pts + np.stack([np.zeros_like(lw), lw * 0.5], axis=1),
                          line_pts[::-1] - np.stack([np.zeros_like(lw), lw * 0.5], axis=1)])
        mask, bbox = mask_from_polys(W, H, [poly])
        a = ink_alpha(mask, self.bank, seed=31, tone=0.35, bleed=0.55, edge=0.2,
                      res_div=2)
        canvas.composite(INK_SOFT, a * 0.42, bbox)

        # 墨滴下落
        t0, t1 = 0.02, 0.70
        if t < t1:
            f = np.clip((t - t0) / (t1 - t0), 0, 1)
            fall = f * f
            y = -H * 0.05 + (surface_y + H * 0.05) * fall
            x = W * 0.5 + np.sin(t * 1.3) * W * 0.004
            r = H * 0.075 * (1.0 + 0.30 * fall)
            self._draw_drop(canvas, x, y, r, fall)
        else:
            # 入水:皇冠水花 + 同心涟漪
            f = np.clip((t - t1) / (t1 - t0) * 1.0, 0, 1)
            self._draw_splash(canvas, W * 0.5, surface_y, H * 0.075, t - t1)

    def _draw_drop(self, canvas: Canvas, x: float, y: float, r: float, fall: float):
        W, H = self.w, self.h
        img = Image.new("L", (W, H), 0)
        d = ImageDraw.Draw(img)
        # 下落中被拉长
        stretch = 1.0 + 0.45 * fall
        d.ellipse([x - r * 0.86, y - r * stretch, x + r * 0.86, y + r * stretch], fill=255)
        # 顶部小尖(墨滴拉丝)
        d.polygon([(x - r * 0.34, y - r * stretch * 0.92),
                   (x + r * 0.34, y - r * stretch * 0.92),
                   (x, y - r * (stretch + 0.85))], fill=255)
        mask = np.asarray(img, np.float32) / 255.0
        a = ink_alpha(mask, self.bank, seed=4, tone=0.22, bleed=0.30, edge=0.5, res_div=3)
        canvas.composite(INK, a * 0.96, (0, 0, W, H))
        # 高光与金色反射
        hi = np.zeros((H, W), np.float32)
        ih = Image.new("L", (W, H), 0)
        dh = ImageDraw.Draw(ih)
        hr = r * 0.26
        dh.ellipse([x - r * 0.34 - hr, y - r * stretch * 0.48 - hr,
                    x - r * 0.34 + hr, y - r * stretch * 0.48 + hr], fill=255)
        hi = np.asarray(ih, np.float32) / 255.0
        canvas.composite(np.array([0.92, 0.90, 0.86], np.float32), hi * 0.55, (0, 0, W, H))
        gd = np.zeros((H, W), np.float32)
        ig = Image.new("L", (W, H), 0)
        dg = ImageDraw.Draw(ig)
        gr = r * 0.15
        dg.ellipse([x + r * 0.30 - gr, y - r * stretch * 0.10 - gr,
                    x + r * 0.30 + gr, y - r * stretch * 0.10 + gr], fill=255)
        gd = np.asarray(ig, np.float32) / 255.0
        canvas.composite(GOLD, gd * 0.75, (0, 0, W, H))

    def _draw_splash(self, canvas: Canvas, x: float, y: float, r: float, dt: float):
        """皇冠水花与扩散涟漪。"""
        W, H = self.w, self.h
        img = Image.new("L", (W, H), 0)
        d = ImageDraw.Draw(img)
        # 冠状水花:放射的尖刺
        spikes = 14
        for i in range(spikes):
            a = np.pi * (0.06 + 0.88 * i / (spikes - 1))
            ln = r * (1.5 + 1.5 * np.sin(i * 1.7) ** 2) * np.clip(dt * 3.4, 0, 1.6)
            w = r * 0.09
            d.polygon([(x + np.cos(a) * r * 0.35, y - np.sin(a) * r * 0.25),
                       (x + np.cos(a) * (r * 0.35 + ln), y - np.sin(a) * (r * 0.25 + ln)),
                       (x + np.cos(a + 0.10) * r * 0.35, y - np.sin(a + 0.10) * r * 0.25)],
                      fill=255)
        # 溅起的墨点
        rng = np.random.default_rng(int(dt * 1000) + 3)
        for _ in range(26):
            a = rng.uniform(-0.15, 3.3)
            dist = r * rng.uniform(1.0, 3.2) * np.clip(dt * 2.2, 0, 1.8)
            rr = rng.uniform(1.5, 6.0)
            px = x + np.cos(a) * dist
            py = y - np.sin(a) * dist * 0.8 + 0.5 * dist * dist * 0.04 * dt
            d.ellipse([px - rr, py - rr, px + rr, py + rr], fill=255)
        mask = np.asarray(img, np.float32) / 255.0
        a = ink_alpha(mask, self.bank, seed=6, tone=0.3, bleed=0.5, edge=0.4, res_div=3)
        canvas.composite(INK, a * 0.9 * np.clip(1.2 - dt * 0.5, 0.2, 1.0), (0, 0, W, H))
        # 同心涟漪
        rip = Image.new("L", (W, H), 0)
        dr = ImageDraw.Draw(rip)
        for k in range(4):
            rr = r * (1.1 + k * 0.85 + dt * 6.0)
            if rr > W:
                break
            dr.ellipse([x - rr, y - rr * 0.22, x + rr, y + rr * 0.22],
                       outline=255, width=max(1, int(r * 0.05)))
        rm = np.asarray(rip, np.float32) / 255.0
        canvas.composite(INK_SOFT, rm * 0.35 * np.clip(1.0 - dt * 0.35, 0, 1), (0, 0, W, H))

    # ============================================================ 第二幕
    def _act2(self, canvas: Canvas, t: float):
        W, H = self.w, self.h
        states, times = self.fluid_states()
        # 取最近的缓存帧
        idx = int(np.clip(np.searchsorted(times, t), 1, len(times) - 1))
        dens = states[idx].astype(np.float32)
        fluid = InkFluid(w=dens.shape[1], h=dens.shape[0], seed=1)
        fluid.density = dens
        alpha = fluid.upsample(W, H)
        # 墨迹由浓转淡,渐渐化开
        fade = np.clip((t - 1.2) / 1.8, 0, 1)
        canvas.composite(INK, alpha * (0.92 - 0.15 * fade), (0, 0, W, H))
        canvas.composite(INK_SOFT, np.clip(alpha - 0.45, 0, 1) * 0.4, (0, 0, W, H))

        # 数十万粒墨尘从水中散开
        f = np.clip((t - 1.25) / 1.75, 0, 1)
        self._render_dust(canvas, t, alpha_weight=0.55)

        # 镜头缓慢拉远,墨迹演化成山脉
        m = np.clip((t - 2.15) / 0.85, 0, 1)
        if m > 0:
            cam = self.cam2d(t)
            self._mountains(canvas, cam, t, reveal=m)
        # 水面淡出
        canvas.composite(PAPER, np.clip(alpha * 0.0, 0, 1), (0, 0, W, H))

    # ============================================================ 第三幕
    def _act3(self, canvas: Canvas, t: float):
        W, H = self.w, self.h
        cam = self.cam2d(t)
        f = np.clip((t - 3.0) / 1.2, 0, 1)
        self._mountains(canvas, cam, t, reveal=f)
        # 朱砂红日
        sun_a = np.clip((t - 3.25) / 0.9, 0, 1)
        if sun_a > 0:
            self._draw_sun(canvas, cam, t, sun_a)
        # 仙鹤
        self._draw_cranes(canvas, cam, t)
        # 云海
        render_cloud_sea(canvas, cam, self.bank, t, world_y=180.0, depth=1.4,
                         thickness=150.0, density=0.38, seed=4)

    # ============================================================ 山与云
    def _mountains(self, canvas: Canvas, cam: Camera, t: float, reveal: float = 1.0):
        # 山脊起伏在世界坐标里很小(与画幅同比例),靠相机上下运动产生层次
        layers = [
            MountainLayer(depth=3.4, base_y=-196, height=118, gray=0.26, rough=1.0,
                          freq=4.2, seed=1, fade=0.34, ridge_w=1.5, spikes=0.10,
                          bottom=150),
            MountainLayer(depth=2.2, base_y=-168, height=162, gray=0.40, rough=1.0,
                          freq=5.6, seed=2, fade=0.34, ridge_w=2.2, spikes=0.28,
                          bottom=160),
            MountainLayer(depth=1.25, base_y=-132, height=212, gray=0.58, rough=1.0,
                          freq=7.4, seed=3, fade=0.34, ridge_w=3.2, spikes=0.45,
                          bottom=165),
            MountainLayer(depth=0.6, base_y=-92, height=272, gray=0.93, rough=1.0,
                          freq=9.8, seed=5, fade=0.34, ridge_w=4.6, spikes=0.65,
                          bottom=150),
        ]
        for i, layer in enumerate(layers):
            drift = t * (4.0 + i * 3.0)
            render_layer(canvas, cam, layer, self.bank, t, drift=drift)
            if i < len(layers) - 1:
                render_mist(canvas, cam, layer.base_y + layer.bottom * 0.70,
                            layer.depth, layer.bottom * 1.25, strength=0.92)

    def _draw_sun(self, canvas: Canvas, cam: Camera, t: float, alpha: float):
        W, H = self.w, self.h
        x, y = W * 0.775, H * 0.235
        r = H * 0.088
        # 日轮:半径带噪声起伏,边缘自然不圆
        nseg = 160
        ang = np.linspace(0, 2 * np.pi, nseg, dtype=np.float32)
        wob = (self.bank.fbm(np.cos(ang) * 2.4 + 5.0, np.sin(ang) * 2.4 + 5.0,
                             octaves=3, idx=12) - 0.5)
        rr = r * (1.0 + wob * 0.055)
        pts = [(x + np.cos(a) * rad, y + np.sin(a) * rad * 0.985)
               for a, rad in zip(ang, rr)]
        img = Image.new("L", (W, H), 0)
        d = ImageDraw.Draw(img)
        d.polygon(pts, fill=255)
        mask = np.asarray(img, np.float32) / 255.0
        # 盘面浓淡:中心略实,边缘洇开
        yy2, xx2 = np.mgrid[0:H, 0:W].astype(np.float32)
        dist = np.sqrt((xx2 - x) ** 2 + (yy2 - y) ** 2) / max(r, 1e-3)
        grad = np.clip(1.0 - (dist ** 2.2), 0.0, 1.0) ** 0.42
        a = ink_alpha(mask, self.bank, seed=12, tone=0.34, bleed=0.62, edge=0.18,
                      res_div=3)
        a = a * (0.72 + 0.34 * grad)
        canvas.composite(CINNABAR, a * alpha * 0.86, (0, 0, W, H))
        # 光晕(局部计算)
        from scipy.ndimage import gaussian_filter
        gp = int(r * 1.9)
        gx0 = max(0, int(x - gp)); gx1 = min(W, int(x + gp) + 1)
        gy0 = max(0, int(y - gp)); gy1 = min(H, int(y + gp) + 1)
        if gx1 > gx0 and gy1 > gy0:
            sub = mask[gy0:gy1, gx0:gx1]
            glow = gaussian_filter(sub, r * 0.42, mode="nearest")
            canvas.composite(np.array([0.93, 0.60, 0.40], np.float32),
                              np.clip(glow - 0.30, 0, 1) * 0.22 * alpha,
                              (gx0, gy0, gx1, gy1))

    def _draw_cranes(self, canvas: Canvas, cam: Camera, t: float):
        """数只仙鹤自右向左飞过山谷。"""
        W, H = self.w, self.h
        cranes = [(0.92, 0.34, 0.72, 0.0), (0.80, 0.27, 0.55, 1.7),
                  (0.70, 0.42, 0.44, 3.1), (0.55, 0.24, 0.33, 4.4)]
        for i, (sx, sy, scale, ph) in enumerate(cranes):
            f = np.clip((t - 3.25 - i * 0.22) / 1.3, 0, 1)
            if f <= 0 or f >= 1:
                continue
            x = W * (sx - f * 0.55)
            y = H * (sy + 0.02 * np.sin(t * 0.8 + ph))
            s = H * 0.075 * scale
            self._draw_crane(canvas, x, y, s, t + ph)

    def _draw_crane(self, canvas: Canvas, x: float, y: float, s: float, t: float):
        """一只仙鹤(向左飞):墨笔写意,身形修长。"""
        W, H = self.w, self.h
        polys = []
        flap = np.sin(t * 4.6)

        def S(pts):
            return catmull_rom(np.asarray(pts, np.float32), n_per_seg=8)

        # 身体(纺锤形)
        body = S([(-0.52, 0.02), (-0.26, -0.06), (0.05, -0.08), (0.30, -0.02),
                  (0.42, 0.06), (0.20, 0.11), (-0.20, 0.10)])
        polys.append(body)
        # 颈(S 形)
        neck = S([(0.34, 0.0), (0.46, -0.24), (0.38, -0.48), (0.46, -0.66)])
        polys.append(neck)
        # 头与喙
        polys.append(S([(0.46, -0.66), (0.52, -0.72), (0.46, -0.78)]))
        polys.append(S([(0.44, -0.72), (0.30, -0.76)]))
        # 双翼(自肩部向后上方扫掠)
        for k, ph in ((0, 0.0), (1, 0.9)):
            lift = flap * (1.0 if k == 0 else 0.82)
            w = S([(0.10, -0.05), (-0.18, -0.30 - lift * 0.34),
                   (-0.58, -0.52 - lift * 0.52), (-1.02, -0.62 - lift * 0.58),
                   (-1.34, -0.56 - lift * 0.50)])
            polys.append(w)
            # 初级飞羽(几笔短促的收锋)
            for j in range(3):
                t0 = 0.45 + j * 0.16
                fx = w[int(t0 * (len(w) - 1))]
                polys.append(S([(fx[0], fx[1]), (fx[0] - 0.16, fx[1] + 0.05),
                                (fx[0] - 0.30, fx[1] + 0.12)]))
        # 尾羽
        polys.append(S([(-0.48, 0.02), (-0.70, 0.05), (-0.88, 0.10)]))
        polys.append(S([(-0.48, 0.05), (-0.66, 0.12), (-0.80, 0.18)]))

        polys = [np.asarray(p, np.float32) * s + np.array([x, y], np.float32)
                 for p in polys]
        mask, bbox = mask_from_polys(W, H, polys)
        a = ink_alpha(mask, self.bank, seed=20 + int(s * 100), tone=0.3, bleed=0.45,
                      edge=0.3, res_div=3)
        canvas.composite(INK, a * 0.88, bbox)

    # ============================================================ 第四幕
    def _act4(self, canvas: Canvas, t: float):
        W, H = self.w, self.h
        cam2 = self.cam2d(t)
        cam3 = self.cam3d(t)
        self._mountains(canvas, cam2, t, reveal=1.0)
        render_cloud_sea(canvas, cam2, self.bank, t, world_y=420.0, depth=1.4,
                         thickness=240.0, density=0.45, seed=4)
        # 谷中涌出的墨
        f = np.clip((t - 4.8) / 1.1, 0, 1)
        self._render_dust(canvas, t, alpha_weight=0.6)
        # 龙
        self._draw_dragon(canvas, cam3, t, act=4)
        # 朱砂红日仍在
        self._draw_sun(canvas, cam2, t, 0.85)

    # ============================================================ 第五幕
    def _act5(self, canvas: Canvas, t: float):
        W, H = self.w, self.h
        cam2 = self.cam2d(t)
        cam3 = self.cam3d(t)
        self._mountains(canvas, cam2, t, reveal=1.0)
        render_cloud_sea(canvas, cam2, self.bank, t, world_y=380.0, depth=1.2,
                         thickness=300.0, density=0.5, seed=6)
        self._draw_dragon(canvas, cam3, t, act=5)
        self._draw_sun(canvas, cam2, t, 0.6)
        # 镜头进入云雾
        p = np.clip((t - 7.7) / 1.5, 0, 1)
        render_wipe_cloud(canvas, cam2, self.bank, t, p * 0.8, seed=5)
        # 雾中两点金光
        if t > 8.35:
            g = np.clip((t - 8.35) / 0.6, 0, 1)
            self._draw_eye_glow(canvas, cam3, t, g)
        # 云雾中的龙影
        if t > 8.5:
            self._draw_dragon(canvas, cam3, t, act=5, silhouette=0.75)
        # 再次覆盖的云
        p2 = np.clip((t - 8.9) / 0.6, 0, 1)
        if p2 > 0:
            render_wipe_cloud(canvas, cam2, self.bank, t, 0.55 + p2 * 0.6, seed=8)

    def _draw_eye_glow(self, canvas: Canvas, cam3: Camera3D, t: float, g: float):
        W, H = self.w, self.h
        rig = self._rig(t, act=5)
        if rig is None:
            return
        screen, depth = cam3.project(rig.pts3)
        from scipy.ndimage import gaussian_filter
        for i in (0, 1):
            p = screen[i]
            buf = np.zeros((H, W), np.float32)
            x0 = max(0, int(p[0] - 60)); x1 = min(W, int(p[0] + 60) + 1)
            y0 = max(0, int(p[1] - 60)); y1 = min(H, int(p[1] + 60) + 1)
            if x1 <= x0 or y1 <= y0:
                continue
            im = Image.new("L", (x1 - x0, y1 - y0), 0)
            dr = ImageDraw.Draw(im)
            dr.ellipse([p[0] - x0 - 7, p[1] - y0 - 7, p[0] - x0 + 7, p[1] - y0 + 7], fill=255)
            buf[y0:y1, x0:x1] = np.asarray(im, np.float32) / 255.0
            glow = gaussian_filter(buf, 18.0, mode="nearest")
            canvas.composite(GOLD_BRIGHT, np.clip(glow * 2.2, 0, 1) * g, (0, 0, W, H))

    # ============================================================ 第六幕
    def _act6(self, canvas: Canvas, t: float):
        W, H = self.w, self.h
        cam2 = self.cam2d(t)
        cam3 = self.cam3d(t)
        self._mountains(canvas, cam2, t, reveal=1.0)
        render_cloud_sea(canvas, cam2, self.bank, t, world_y=300.0, depth=1.0,
                         thickness=320.0, density=0.5, seed=6)
        self._draw_sun(canvas, cam2, t, 0.75)
        self._draw_dragon(canvas, cam3, t, act=6)
        # 龙吟激起的墨尘与云雾
        f = np.clip((t - 10.4) / 1.6, 0, 1)
        self._render_dust(canvas, t, alpha_weight=0.5)

    # ============================================================ 第七幕
    def _act7(self, canvas: Canvas, t: float):
        W, H = self.w, self.h
        cam2 = self.cam2d(t)
        cam3 = self.cam3d(t)
        self._mountains(canvas, cam2, t, reveal=1.0)
        render_cloud_sea(canvas, cam2, self.bank, t, world_y=240.0, depth=0.8,
                         thickness=360.0, density=0.45, seed=9)
        self._draw_dragon(canvas, cam3, t, act=7)
        # 速度感:前景墨线掠过
        self._draw_speed_lines(canvas, t)

    def _draw_speed_lines(self, canvas: Canvas, t: float):
        """贴身穿行时的运动模糊墨线。"""
        W, H = self.w, self.h
        f = np.clip((t - 12.3) / 1.4, 0, 1)
        if f <= 0:
            return
        rng = np.random.default_rng(int(t * 60) % 9999)
        polys = []
        for _ in range(26):
            y = rng.uniform(0.08, 0.92) * H
            ln = rng.uniform(0.12, 0.45) * W * (0.4 + f)
            x = rng.uniform(-0.2, 1.1) * W
            th = rng.uniform(1.0, 3.4)
            polys.append([(x, y), (x + ln * np.cos(th), y + ln * np.sin(th))])
        img = Image.new("L", (W, H), 0)
        d = ImageDraw.Draw(img)
        for p in polys:
            d.line(p, fill=255, width=max(1, int(H * 0.0022 * (0.5 + f))))
        mask = np.asarray(img, np.float32) / 255.0
        from scipy.ndimage import gaussian_filter
        m = gaussian_filter(mask, H * 0.006, mode="nearest")
        canvas.composite(INK, np.clip(m * 2.0, 0, 1) * 0.20 * f, (0, 0, W, H))

    # ============================================================ 第八幕
    def _act8(self, canvas: Canvas, t: float):
        W, H = self.w, self.h
        cam2 = self.cam2d(t)
        cam3 = self.cam3d(t)
        fade = np.clip((t - 13.8) / 1.0, 0, 1)
        self._mountains(canvas, cam2, t, reveal=1.0 - 0.35 * fade)
        render_cloud_sea(canvas, cam2, self.bank, t, world_y=150.0, depth=1.4,
                         thickness=150.0, density=0.30 * (1 - 0.5 * fade), seed=4)
        self._draw_sun(canvas, cam2, t, 0.5 * (1 - fade))
        # 龙盘旋
        self._draw_dragon(canvas, cam3, t, act=8)
        # 龙尾化作墨尘
        f = np.clip((t - 15.2) / 1.6, 0, 1)
        self._render_dust(canvas, t, alpha_weight=0.5)

    # ============================================================ 第九幕
    def _act9(self, canvas: Canvas, t: float):
        W, H = self.w, self.h
        cam2 = self.cam2d(t)
        cam3 = self.cam3d(t)
        fade = np.clip((t - 16.9) / 1.5, 0, 1)
        # 山脉与云雾缓慢淡去,只留淡淡轮廓
        self._mountains(canvas, cam2, t, reveal=1.0 - 0.93 * fade)
        render_cloud_sea(canvas, cam2, self.bank, t, world_y=150.0, depth=1.4,
                         thickness=150.0, density=0.28 * (1 - fade), seed=4)
        self._draw_sun(canvas, cam2, t, 0.35 * (1 - fade))
        # 墨龙圆环
        ring_a = np.clip((t - 16.9) / 0.8, 0, 1)
        self._draw_ink_ring(canvas, cam3, t, ring_a)
        # 书法
        prog = np.clip((t - 17.10) / 1.65, 0, 1)
        if prog > 0:
            cal.render_calligraphy(canvas, self.bank, prog,
                                   centre=(0.5, 0.50), block=H * 0.235, seed=21)
        cal.render_seal(canvas, self.bank, prog, anchor=(0.578, 0.665),
                        size=H * 0.095, seed=33)
        # 细小墨尘缓慢飘散
        f = np.clip((t - 17.0) / 2.6, 0, 1)
        self._render_dust(canvas, t, alpha_weight=0.35)

    def _draw_ink_ring(self, canvas: Canvas, cam3: Camera3D, t: float, alpha: float):
        """龙化作的水墨圆环(毛笔圆环,带干湿与飞白)。"""
        W, H = self.w, self.h
        if alpha <= 0.01:
            return
        n = 220
        th = np.linspace(0, 2 * np.pi, n, dtype=np.float32)
        pts = np.stack([CIRCLE_CENTER[0] + CIRCLE_RADIUS * np.cos(th),
                        CIRCLE_CENTER[1] + CIRCLE_RADIUS * np.sin(th),
                        CIRCLE_CENTER[2] + CIRCLE_TILT * np.sin(2 * th)], axis=1)
        screen, depth = cam3.project(pts)
        widths = np.full(n, 96.0, np.float32) * cam3.focal / np.maximum(depth, 1e-3)
        # 笔锋:一段饱满、一段渐收,首尾出锋(与龙身宽度衔接)
        env = 0.52 + 0.62 * np.sin(th * 1.0 + 1.15) ** 2
        widths = widths * env
        widths[0] *= 0.35
        widths[-1] *= 0.25
        nrm = normals_of(screen)
        polys = []
        for i in range(n):
            j = (i + 1) % n
            polys.append([screen[i] + nrm[i] * widths[i], screen[j] + nrm[j] * widths[j],
                          screen[j] - nrm[j] * widths[j], screen[i] - nrm[i] * widths[i]])
        mask, bbox = mask_from_polys(W, H, polys)
        if mask.size == 0:
            return
        a = ink_alpha(mask, self.bank, seed=41, tone=0.34, bleed=0.55, edge=0.5,
                      dry=0.42, streak_dir=(1.0, 0.3), streak_scale=(1.0, 18.0),
                      res_div=3)
        canvas.composite(INK, a * 0.97 * alpha, bbox)
        canvas.composite(INK_SOFT, np.clip(a - 0.62, 0, 1) * 0.4 * alpha, bbox)

    # ============================================================ 龙
    def _rig(self, t: float, act: int):
        """按幕构建龙的骨架。"""
        if act in (8,):
            return self._rig_circle(t)
        if act == 9:
            return None
        wave_amp = 190.0
        wave_k = 1.15
        wave_f = 1.25
        lag = 2.9
        radius_scale = 1.0
        mouth = 0.0
        head_scale = 1.0
        if act == 6:
            mouth = float(np.clip((t - 10.9) / 0.5, 0, 1) * np.clip((12.35 - t) / 0.5, 0, 1))
            wave_amp = 120.0
            wave_f = 1.6
        elif act == 7:
            wave_amp = 90.0
            wave_f = 2.2
            mouth = 0.35
        elif act == 5:
            wave_amp = 150.0
        return build_rig(self.path, t, lag=lag, samples=190, wave_amp=wave_amp,
                         wave_k=wave_k, wave_f=wave_f, radius_scale=radius_scale,
                         head_scale=head_scale, mouth=mouth)

    def _rig_circle(self, t: float):
        """第八幕:龙沿圆轨迹盘旋,身体铺满整个圆环。"""
        n = 200
        s = np.linspace(0.0, 1.0, n, dtype=np.float32)
        th0 = circle_theta(t)
        # 身体沿圆弧向后铺开(总弧长 = 一个圆)
        arc = s * 2.0 * np.pi
        th = th0 - arc
        pts = np.stack([
            CIRCLE_CENTER[0] + CIRCLE_RADIUS * np.cos(th),
            CIRCLE_CENTER[1] + CIRCLE_RADIUS * np.sin(th),
            CIRCLE_CENTER[2] + CIRCLE_TILT * np.sin(2 * th),
        ], axis=1)
        from .dragon import BODY_RADIUS, radius_profile
        rad = radius_profile(s) * BODY_RADIUS * 1.05
        from .dragon import DragonRig
        return DragonRig(pts.astype(np.float32), rad, s, 0.78, 0.0, 1.0,
                         outward_center=CIRCLE_CENTER)

    def _draw_dragon(self, canvas: Canvas, cam3: Camera3D, t: float, act: int,
                     silhouette: float = 0.0):
        rig = self._rig(t, act)
        if rig is None:
            return
        brush = float(np.clip((t - 15.0) / 1.8, 0, 1)) if act == 8 else 0.0
        reveal = float(np.clip((t - 4.9) / 2.2, 0, 1)) if act == 4 else 1.0
        if act == 8:
            reveal = float(np.clip(1.0 - (t - 15.4) / 1.3, 0, 1))
        r = DragonRender(canvas, cam3, self.bank, rig, time=t, mode="normal",
                         reveal=reveal, brush=brush)
        r.draw()

    # ============================================================ 粒子
    def _render_dust(self, canvas: Canvas, t: float, alpha_weight: float = 0.6):
        self.dust.render(canvas, t, dust_alpha=alpha_weight, gold_alpha=0.85,
                         blur=2.6)
