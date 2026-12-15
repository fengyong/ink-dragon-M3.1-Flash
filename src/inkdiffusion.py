"""墨在水中的扩散与渗透(第二幕):半拉格朗日平流 + 涡量约束 + 扩散。

在低分辨率网格上求解,再上采样成宣纸上的洇墨。
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates, zoom as scizoom

from .noise import NoiseBank
from .palette import INK, INK_SOFT


class InkFluid:
    """墨-水流体场。"""

    def __init__(self, w: int = 320, h: int = 180, seed: int = 3):
        self.w = w
        self.h = h
        self.density = np.zeros((h, w), dtype=np.float32)
        self.vel = np.zeros((h, w, 2), dtype=np.float32)
        self.bank = NoiseBank(seed)

    # ---------------------------------------------------------- 基础操作
    def _sample(self, field: np.ndarray, px: np.ndarray, py: np.ndarray) -> np.ndarray:
        h, w = self.h, self.w
        coords = np.stack([py, px])
        return map_coordinates(field, coords, order=1, mode="nearest")

    def advect(self, dt: float) -> None:
        h, w = self.h, self.w
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        # 速度单位:格/秒
        px = xx - self.vel[..., 0] * dt
        py = yy - self.vel[..., 1] * dt
        self.density = self._sample(self.density, px, py)
        vx = self._sample(self.vel[..., 0], px, py)
        vy = self._sample(self.vel[..., 1], px, py)
        self.vel[..., 0] = vx
        self.vel[..., 1] = vy

    def vorticity(self) -> np.ndarray:
        dvydx = np.gradient(self.vel[..., 1], axis=1)
        dvxdy = np.gradient(self.vel[..., 0], axis=0)
        return dvydx - dvxdy

    def confine(self, dt: float, eps: float = 0.28) -> None:
        """涡量约束,让墨丝像云海一样翻涌。"""
        w = self.vorticity()
        wy, wx = np.gradient(w)
        mag = np.sqrt(wx**2 + wy**2) + 1e-5
        nx = wy / mag
        ny = -wx / mag
        self.vel[..., 0] += eps * (nx * w) * dt * 60.0
        self.vel[..., 1] += eps * (ny * w) * dt * 60.0

    def diffuse(self, dt: float, rate: float = 0.9) -> None:
        k = 0.4 + rate * dt * 3.0
        self.density = gaussian_filter(self.density, k, mode="nearest")
        self.vel[..., 0] = gaussian_filter(self.vel[..., 0], k * 0.5, mode="nearest")
        self.vel[..., 1] = gaussian_filter(self.vel[..., 1], k * 0.5, mode="nearest")

    def step(self, dt: float) -> None:
        self.advect(dt)
        self.confine(dt)
        self.diffuse(dt)
        self.vel *= 0.985
        self.density *= 0.995

    # ---------------------------------------------------------- 注入
    def inject_blob(self, cx: float, cy: float, radius: float, amount: float,
                    vx: float = 0.0, vy: float = 0.0) -> None:
        h, w = self.h, self.w
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        d2 = (xx - cx) ** 2 + (yy - cy) ** 2
        m = np.exp(-d2 / max(radius * radius, 1e-4))
        self.density += m * amount
        self.vel[..., 0] += m * vx
        self.vel[..., 1] += m * vy

    def inject_swirl(self, cx: float, cy: float, radius: float, strength: float) -> None:
        """在一点周围注入旋涡速度场。"""
        h, w = self.h, self.w
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        dx = xx - cx
        dy = yy - cy
        r = np.sqrt(dx**2 + dy**2) + 1e-3
        fall = np.exp(-(r**2) / max(radius * radius, 1e-4))
        self.vel[..., 0] += (-dy / r) * fall * strength
        self.vel[..., 1] += (dx / r) * fall * strength

    # ---------------------------------------------------------- 输出
    def render_alpha(self) -> np.ndarray:
        """密度 → 墨的浓淡 alpha(带边缘渗透感)。"""
        d = self.density
        soft = gaussian_filter(d, 1.1, mode="nearest")
        a = np.clip(soft * 1.25, 0, 1)
        # 墨分五色:浓处更黑
        core = np.clip((d - 0.55) * 2.4, 0, 1)
        return np.clip(a * 0.85 + core * 0.35, 0, 1)

    def upsample(self, W: int, H: int) -> np.ndarray:
        a = self.render_alpha()
        a = scizoom(a, (H / self.h, W / self.w), order=1)
        if a.shape != (H, W):
            pad = np.zeros((H, W), np.float32)
            pad[:min(H, a.shape[0]), :min(W, a.shape[1])] = a[:H, :W]
            a = pad
        return a


def render_ink_field(canvas, alpha_full: np.ndarray, tone: float = 0.5) -> None:
    """把墨场以浓淡墨色压到画布上。"""
    W, H = canvas.w, canvas.h
    a = np.clip(alpha_full, 0, 1)
    canvas.composite(INK, a * 0.9, (0, 0, W, H))
    canvas.composite(INK_SOFT, np.clip(a - 0.5, 0, 1) * 0.5 * tone, (0, 0, W, H))
