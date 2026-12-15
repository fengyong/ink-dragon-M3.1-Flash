"""2.5D 相机:缩放 / 平移 / 分层视差。

世界坐标以 zoom=1 时 1 单位 = 1 像素计。深度 depth 越大层越远,
受相机运动的影响越小(视差),depth=0 为最近景(与相机同步)。
"""
from __future__ import annotations

import numpy as np


def smoothstep(t: float) -> float:
    t = min(max(t, 0.0), 1.0)
    return t * t * (3.0 - 2.0 * t)


def ease_in_out(t: float) -> float:
    return smoothstep(t)


class Camera:
    """当前相机状态。"""

    def __init__(self, w: int, h: int, zoom: float = 1.0, cx: float = 0.0, cy: float = 0.0):
        self.w = w
        self.h = h
        self.zoom = zoom
        self.cx = cx
        self.cy = cy

    def scale_at(self, depth: float) -> float:
        return self.zoom / (1.0 + depth)

    def project(self, pts: np.ndarray, depth: float = 0.0) -> np.ndarray:
        """世界坐标 -> 屏幕坐标。pts 为 (...,2)。"""
        s = self.scale_at(depth)
        out = (np.asarray(pts, dtype=np.float32) - np.array([self.cx, self.cy], np.float32)) * s
        out = out + np.array([self.w * 0.5, self.h * 0.5], np.float32)
        return out

    def project_scalar(self, x: float, y: float, depth: float = 0.0):
        s = self.scale_at(depth)
        return ((x - self.cx) * s + self.w * 0.5, (y - self.cy) * s + self.h * 0.5)


class Camera3D:
    """三维透视相机(世界坐标: x 右, y 上, z 朝向观察者)。

    龙体、群山都用真实透视投影,避免"贴图感"。
    """

    def __init__(self, w: int, h: int, pos=(0.0, 0.0, -3000.0),
                 target=(0.0, 0.0, 0.0), fov_deg: float = 38.0, roll: float = 0.0,
                 up=(0.0, 1.0, 0.0)):
        self.w = w
        self.h = h
        self.pos = np.asarray(pos, dtype=np.float32)
        self.target = np.asarray(target, dtype=np.float32)
        self.fov_deg = fov_deg
        self.roll = roll
        self.up_hint = np.asarray(up, dtype=np.float32)

    # ------------------------------------------------------------------ 基
    def _basis(self):
        fwd = self.target - self.pos
        fwd = fwd / (np.linalg.norm(fwd) + 1e-6)
        # 世界 +x 必须出现在屏幕右侧(镜头朝 +z、上方为 +y 时)
        right = np.cross(self.up_hint, fwd)
        nr = np.linalg.norm(right)
        if nr < 1e-5:
            right = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        else:
            right = right / nr
        up = np.cross(fwd, right)
        if abs(self.roll) > 1e-6:
            c, s = np.cos(self.roll), np.sin(self.roll)
            right, up = right * c + up * s, up * c - right * s
        return right, up, fwd

    @property
    def focal(self) -> float:
        return (self.h * 0.5) / np.tan(np.radians(self.fov_deg) * 0.5)

    def project(self, pts: np.ndarray):
        """世界坐标 (...,3) → 屏幕 (...,2) 与相机深度 (...,)。"""
        right, up, fwd = self._basis()
        v = np.asarray(pts, dtype=np.float32) - self.pos
        xc = v @ right
        yc = v @ up
        zc = v @ fwd
        zc = np.maximum(zc, 1e-3)
        f = self.focal
        sx = self.w * 0.5 + xc * f / zc
        sy = self.h * 0.5 - yc * f / zc
        return np.stack([sx, sy], axis=-1), zc

    def project_scale(self, depth: float) -> float:
        """世界单位长度在给定深度处的屏幕像素长度。"""
        return self.focal / max(depth, 1e-3)


class CameraTrack3D:
    """三维相机关键帧插值(pos / target / fov / roll)。"""

    def __init__(self, w: int, h: int, keys):
        self.w = w
        self.h = h
        self.keys = sorted(keys, key=lambda k: k[0])

    def at(self, t: float) -> Camera3D:
        ks = self.keys
        if t <= ks[0][0]:
            k = ks[0]
            return Camera3D(self.w, self.h, k[1], k[2], k[3], k[4])
        if t >= ks[-1][0]:
            k = ks[-1]
            return Camera3D(self.w, self.h, k[1], k[2], k[3], k[4])
        for i in range(len(ks) - 1):
            t0 = ks[i][0]
            t1 = ks[i + 1][0]
            if t0 <= t <= t1:
                f = smoothstep((t - t0) / max(t1 - t0, 1e-6))
                a, b = ks[i], ks[i + 1]
                pos = np.asarray(a[1]) * (1 - f) + np.asarray(b[1]) * f
                tgt = np.asarray(a[2]) * (1 - f) + np.asarray(b[2]) * f
                fov = a[3] + (b[3] - a[3]) * f
                roll = a[4] + (b[4] - a[4]) * f
                return Camera3D(self.w, self.h, pos, tgt, fov, roll)
        k = ks[-1]
        return Camera3D(self.w, self.h, k[1], k[2], k[3], k[4])


class CameraTrack:
    """按时间插值的关键帧相机。"""

    def __init__(self, w: int, h: int, keys):
        """keys: [(time, zoom, cx, cy), ...] 时间递增。"""
        self.w = w
        self.h = h
        self.keys = sorted(keys, key=lambda k: k[0])

    def at(self, t: float) -> Camera:
        ks = self.keys
        if t <= ks[0][0]:
            _, z, cx, cy = ks[0]
            return Camera(self.w, self.h, z, cx, cy)
        if t >= ks[-1][0]:
            _, z, cx, cy = ks[-1]
            return Camera(self.w, self.h, z, cx, cy)
        for i in range(len(ks) - 1):
            t0, z0, x0, y0 = ks[i]
            t1, z1, x1, y1 = ks[i + 1]
            if t0 <= t <= t1:
                f = smoothstep((t - t0) / max(t1 - t0, 1e-6))
                z = z0 + (z1 - z0) * f
                cx = x0 + (x1 - x0) * f
                cy = y0 + (y1 - y0) * f
                return Camera(self.w, self.h, z, cx, cy)
        return Camera(self.w, self.h, ks[-1][1], ks[-1][2], ks[-1][3])
