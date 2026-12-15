"""粒子系统:墨尘(数十万级)与金色微粒。

关键设计:粒子运动是**纯解析函数**(只依赖自身随机常量与时间),
不依赖逐帧积分,因此多进程并行渲染时结果完全一致(不会闪烁)。
渲染用 bincount 泼溅到半分辨率缓冲,再柔化上采样。
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter, zoom as scizoom

from .ink import Canvas
from .palette import GOLD, GOLD_BRIGHT, INK, INK_SOFT


class DustEmitter:
    """一片尘/雾的发射器(解析式)。

    t0/t1   : 发射窗口
    life    : 粒子寿命(秒)
    origin  : 发射中心(屏幕或世界坐标)
    spread  : 发射区域的横向/纵向扩散
    radius  : 轨道半径(形成旋涡)
    orbit   : 轨道角速度范围
    speed   : 漂移速度范围
    count   : 粒子数
    """

    def __init__(self, t0: float, t1: float, origin, spread=(0.0, 0.0),
                 radius: float = 0.0, orbit=(0.2, 1.0), speed=(0.0, 40.0),
                 life: float = 2.0, kind: int = 0, size: float = 1.0,
                 count: int = 1000, seed: int = 0, stagger: float = 0.0,
                 rise: float = 0.0, swirl: float = 0.0):
        self.t0 = t0
        self.t1 = t1
        self.origin = np.asarray(origin, dtype=np.float32)
        self.spread = spread
        self.radius = radius
        self.orbit = orbit
        self.speed = speed
        self.life = life
        self.kind = kind
        self.size = size
        self.count = count
        self.seed = seed
        self.stagger = stagger
        self.rise = rise
        self.swirl = swirl
        self._cache = None

    def _consts(self):
        if self._cache is None:
            rng = np.random.default_rng(self.seed)
            n = self.count
            c = {
                "ox": self.origin[0] + rng.normal(0.0, self.spread[0], n).astype(np.float32),
                "oy": self.origin[1] + rng.normal(0.0, self.spread[1], n).astype(np.float32),
                "R": rng.uniform(0.0, self.radius, n).astype(np.float32),
                "w": rng.uniform(self.orbit[0], self.orbit[1], n).astype(np.float32),
                "ph": rng.uniform(0.0, 2.0 * np.pi, n).astype(np.float32),
                "spd": rng.uniform(self.speed[0], self.speed[1], n).astype(np.float32),
                "dir": rng.normal(0.0, 1.0, (n, 2)).astype(np.float32),
                "size": self.size * rng.uniform(0.45, 1.6, n).astype(np.float32),
                "delay": (np.arange(n) / max(n - 1, 1) * self.stagger).astype(np.float32),
            }
            d = c["dir"]
            ln = np.linalg.norm(d, axis=1, keepdims=True)
            ln[ln < 1e-6] = 1.0
            c["dir"] = d / ln
            self._cache = c
        return self._cache

    def sample(self, t: float):
        """返回 (x, y, alpha, size, kind) 。"""
        if t < self.t0 - 0.05:
            return None
        c = self._consts()
        age = t - self.t0 - c["delay"]
        alive = (age > 0.0) & (age < self.life)
        if not np.any(alive):
            return None
        age_a = age[alive]
        x = c["ox"][alive] + c["dir"][alive, 0] * c["spd"][alive] * age_a \
            + c["R"][alive] * np.cos(c["w"][alive] * age_a + c["ph"][alive])
        y = c["oy"][alive] + c["dir"][alive, 1] * c["spd"][alive] * age_a \
            + c["R"][alive] * np.sin(c["w"][alive] * age_a + c["ph"][alive])
        if self.rise:
            y = y - self.rise * age_a * age_a * 0.5
        if self.swirl:
            dx = x - self.origin[0]
            dy = y - self.origin[1]
            r = np.sqrt(dx * dx + dy * dy) + 1e-3
            x = x + (-dy / r) * self.swirl * age_a * 0.12
            y = y + (dx / r) * self.swirl * age_a * 0.12
        fade = np.clip(age_a / max(self.life * 0.25, 1e-3), 0, 1) \
            * np.clip((self.life - age_a) / max(self.life * 0.45, 1e-3), 0, 1)
        return x, y, fade, c["size"][alive], np.full(x.shape, self.kind, np.int8)


class DustField:
    """若干发射器组成的尘雾场。"""

    def __init__(self):
        self.emitters: list[DustEmitter] = []

    def add(self, emitter: DustEmitter) -> None:
        self.emitters.append(emitter)

    def render(self, canvas: Canvas, t: float, div: int = 2, dust_alpha: float = 1.0,
               gold_alpha: float = 0.9, blur: float = 1.2,
               dust_color=INK, gold_color=GOLD) -> None:
        W, H = canvas.w, canvas.h
        hw, hh = W // div, H // div
        n_cells = hw * hh
        dust_buf = np.zeros(n_cells, dtype=np.float32)
        gold_buf = np.zeros(n_cells, dtype=np.float32)
        any_dust = False
        any_gold = False
        for em in self.emitters:
            s = em.sample(t)
            if s is None:
                continue
            x, y, fade, size, kind = s
            xi = np.clip((x / div).astype(np.int32), 0, hw - 1)
            yi = np.clip((y / div).astype(np.int32), 0, hh - 1)
            idx = yi * hw + xi
            bright = fade * np.clip(size * 0.35, 0.08, 1.6)
            if em.kind == 1:
                gold_buf += np.bincount(idx, weights=bright, minlength=n_cells)
                any_gold = True
            else:
                dust_buf += np.bincount(idx, weights=bright, minlength=n_cells)
                any_dust = True
        if any_dust:
            buf = gaussian_filter(dust_buf.reshape(hh, hw), blur, mode="nearest")
            a = 1.0 - np.exp(-buf * 0.30)
            af = _up(a, div, H, W)
            canvas.composite(dust_color, af * dust_alpha * 0.55, (0, 0, W, H))
        if any_gold:
            buf = gaussian_filter(gold_buf.reshape(hh, hw), blur * 0.9, mode="nearest")
            a = 1.0 - np.exp(-buf * 0.75)
            af = _up(a, div, H, W)
            canvas.composite(gold_color, af * gold_alpha * 0.75, (0, 0, W, H))
            canvas.composite(GOLD_BRIGHT, np.clip(af - 0.62, 0, 1) * 0.5 * gold_alpha,
                              (0, 0, W, H))


def _up(a: np.ndarray, div: int, H: int, W: int) -> np.ndarray:
    af = scizoom(a, (div, div), order=1)
    if af.shape == (H, W):
        return af
    pad = np.zeros((H, W), np.float32)
    pad[:min(H, af.shape[0]), :min(W, af.shape[1])] = af[:H, :W]
    return pad


class ParticleField:
    """状态式粒子池(保留给需要连续累积的场合)。"""

    def __init__(self, capacity: int = 240_000, seed: int = 7):
        self.cap = capacity
        self.rng = np.random.default_rng(seed)
        self.pos = np.zeros((capacity, 2), dtype=np.float32)
        self.vel = np.zeros((capacity, 2), dtype=np.float32)
        self.life = np.zeros(capacity, dtype=np.float32)
        self.max_life = np.ones(capacity, dtype=np.float32)
        self.size = np.ones(capacity, dtype=np.float32)
        self.kind = np.zeros(capacity, dtype=np.int8)
        self.cursor = 0

    def emit(self, x, y, vx, vy, life, size, kind, spread=0.0, jitter=(0, 0),
             n=1) -> None:
        if n <= 0:
            return
        idx = (self.cursor + np.arange(n)) % self.cap
        self.cursor = int((self.cursor + n) % self.cap)
        rx = np.asarray(vx, dtype=np.float32)
        rx = np.full(n, rx, np.float32) if rx.ndim == 0 else rx
        ry = np.asarray(vy, dtype=np.float32)
        ry = np.full(n, ry, np.float32) if ry.ndim == 0 else ry
        rl = np.asarray(life, dtype=np.float32)
        rl = np.full(n, rl, np.float32) if rl.ndim == 0 else rl
        rs = np.asarray(size, dtype=np.float32)
        rs = np.full(n, rs, np.float32) if rs.ndim == 0 else rs
        jx = self.rng.normal(0.0, jitter[0], n).astype(np.float32)
        jy = self.rng.normal(0.0, jitter[1], n).astype(np.float32)
        self.pos[idx, 0] = x + jx + self.rng.normal(0.0, spread, n).astype(np.float32)
        self.pos[idx, 1] = y + jy + self.rng.normal(0.0, spread, n).astype(np.float32)
        self.vel[idx, 0] = rx
        self.vel[idx, 1] = ry
        self.life[idx] = rl
        self.max_life[idx] = rl
        self.size[idx] = rs
        self.kind[idx] = kind
