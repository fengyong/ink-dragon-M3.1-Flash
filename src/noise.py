"""程序化噪声:值噪声(fBm)、域扭曲、脊状噪声。

纯 numpy 实现,用于宣纸纤维、云雾、墨迹渗透、飞白笔触等所有纹理。
"""
from __future__ import annotations

import numpy as np


class ValueNoise:
    """周期性值噪声,双线性 + smoothstep 插值。"""

    def __init__(self, seed: int = 0, size: int = 256):
        rng = np.random.default_rng(seed)
        self.size = size
        self.grid = rng.random((size, size), dtype=np.float32)

    def sample(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        s = self.size
        x = np.asarray(x, dtype=np.float32)
        y = np.asarray(y, dtype=np.float32)
        x0 = np.floor(x)
        y0 = np.floor(y)
        fx = (x - x0).astype(np.float32)
        fy = (y - y0).astype(np.float32)
        x0 = x0.astype(np.int64) % s
        y0 = y0.astype(np.int64) % s
        x1 = (x0 + 1) % s
        y1 = (y0 + 1) % s
        # smoothstep 让噪声更柔和
        u = fx * fx * (3.0 - 2.0 * fx)
        v = fy * fy * (3.0 - 2.0 * fy)
        g = self.grid
        v00 = g[y0, x0]
        v10 = g[y0, x1]
        v01 = g[y1, x0]
        v11 = g[y1, x1]
        a = v00 + (v10 - v00) * u
        b = v01 + (v11 - v01) * u
        return a + (b - a) * v


class NoiseBank:
    """一组不同频率/种子的噪声,供各模块取用(避免每帧重复生成随机网格)。"""

    def __init__(self, seed: int = 0):
        self.seed = seed
        self._cache: dict[int, ValueNoise] = {}

    def noise(self, idx: int = 0, size: int = 256) -> ValueNoise:
        key = idx * 100003 + size
        n = self._cache.get(key)
        if n is None:
            n = ValueNoise(self.seed + idx * 7919, size)
            self._cache[key] = n
        return n

    def fbm(self, x, y, octaves: int = 4, lacunarity: float = 2.0,
            gain: float = 0.5, idx: int = 0) -> np.ndarray:
        total = None
        amp = 1.0
        norm = 0.0
        freq = 1.0
        for o in range(octaves):
            n = self.noise(idx + o)
            v = n.sample(x * freq, y * freq)
            if total is None:
                total = v * amp
            else:
                total += v * amp
            norm += amp
            amp *= gain
            freq *= lacunarity
        return total / max(norm, 1e-6)

    def ridged(self, x, y, octaves: int = 4, idx: int = 0) -> np.ndarray:
        total = None
        amp = 1.0
        norm = 0.0
        freq = 1.0
        for o in range(octaves):
            n = self.noise(idx + 50 + o)
            v = 1.0 - np.abs(n.sample(x * freq, y * freq) * 2.0 - 1.0)
            v = v * v
            if total is None:
                total = v * amp
            else:
                total += v * amp
            norm += amp
            amp *= 0.55
            freq *= 2.07
        return total / max(norm, 1e-6)

    def warp(self, x, y, strength: float = 0.6, octaves: int = 4,
             idx: int = 0) -> tuple[np.ndarray, np.ndarray]:
        """域扭曲,返回扭曲后的 (x, y) 坐标,用于云雾与墨迹流动。"""
        q1 = self.fbm(x, y, octaves=octaves, idx=idx + 200)
        q2 = self.fbm(x + 5.2, y + 1.3, octaves=octaves, idx=idx + 300)
        return x + strength * q1, y + strength * q2


def grid_coords(h: int, w: int, freq: float, ox: float = 0.0, oy: float = 0.0):
    """生成以像素为单位的噪声采样网格。"""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    return xx / w * freq + ox, yy / h * freq + oy


def smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - edge0) / max(edge1 - edge0, 1e-6), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def clamp01(x: np.ndarray) -> np.ndarray:
    return np.clip(x, 0.0, 1.0)
