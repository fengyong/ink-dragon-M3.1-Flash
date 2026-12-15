#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""《墨龙》(Ink Dragon) — 原创中国古风电影配乐与音效合成器。

20.000s / 48kHz / 立体声 / 16bit PCM WAV。

全部声音均由 numpy + scipy 数字合成:振荡器、噪声、滤波、调制、包络与
算法合成(Karplus-Strong 拨弦、FM 龙吟、Schroeder 梳状/全通混响、合成脉冲
响应卷积混响)。不联网、不调用任何 AI 音乐 / 音频生成服务。

用法:
    cd <project> && .venv/bin/python src/audio.py
    .venv/bin/python src/audio.py --out /tmp/molong.wav
"""
from __future__ import annotations

import argparse
import math
import os
import wave

import numpy as np
from scipy import signal
from scipy.ndimage import gaussian_filter1d

# ----------------------------------------------------------------- 输出规格
SR = 48000
DURATION = 20.0
NFRAMES = int(round(SR * DURATION))          # 960000
SEED = 20241215
PEAK_CEIL_DBFS = -1.0                        # 峰值硬上限
DIAG = False                                 # 打开后打印各总线分段电平

_HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(_HERE)
DEFAULT_OUT = os.path.join(PROJECT_ROOT, "assets", "audio", "molong.wav")
REF_PNG = os.path.join(PROJECT_ROOT, "assets", "ref", "audio_waveform.png")

# ----------------------------------------------------------------- 音名频率
A4 = 440.0


def note(semitones_from_a4: float) -> float:
    return A4 * (2.0 ** (semitones_from_a4 / 12.0))


# D 宫五声:D  E  F#  A  B   (+C 作为羽调色彩)
D3, E3, Fs3, A3, B3 = note(-31), note(-29), note(-28), note(-26), note(-25)
D4, E4, Fs4, G4, A4, B4, C5 = (note(x) for x in (-19, -17, -16, -15, -13, -11, -9))
D5, E5, Fs5, A5, B5, D6 = (note(x) for x in (-7, -5, -4, -2, -1, 1))


# ================================================================= 基础工具
def dbfs(x: float) -> float:
    return 20.0 * math.log10(max(float(x), 1e-12))


def rms_of(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    return float(np.sqrt(np.mean(np.square(x)))) if x.size else 0.0


def smoothstep(t: np.ndarray) -> np.ndarray:
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def rng_for(tag: int) -> np.random.Generator:
    """固定种子派生的独立随机流,保证脚本可复现。"""
    return np.random.default_rng([SEED, tag])


def add_at(dst: np.ndarray, src: np.ndarray, t0: float, gain: float = 1.0) -> None:
    """把 src 叠加到 dst 的 t0 秒位置。"""
    i = int(round(t0 * SR))
    if i < 0:
        src = src[-i:]
        i = 0
    if src.size == 0:
        return
    j = min(len(dst), i + len(src))
    if j > i:
        dst[i:j] += src[: j - i] * gain


def fade_edges(x: np.ndarray, fin: float = 0.006, fout: float = 0.05) -> np.ndarray:
    """两端做平滑淡入淡出,杜绝 click。"""
    x = x.copy()
    n = len(x)
    a = min(int(fin * SR), n // 2)
    b = min(int(fout * SR), n // 2)
    if a > 1:
        x[:a] *= smoothstep(np.arange(a) / a)
    if b > 1:
        x[-b:] *= smoothstep(np.arange(b)[::-1] / b)
    return x


def norm_peak(x: np.ndarray, p: float = 0.9) -> np.ndarray:
    """峰值归一(保持总线内部动态不变,只统一绝对电平)。"""
    x = np.asarray(x, dtype=np.float64)
    m = float(np.max(np.abs(x))) if x.size else 0.0
    return x * (p / m) if m > 1e-9 else x


# ================================================================= DSP 工具
def _sos_low(fc: float, sr: int = SR, order: int = 2) -> np.ndarray:
    fc = float(np.clip(fc, 20.0, sr * 0.45))
    return signal.butter(order, fc / (sr * 0.5), btype="low", output="sos")


def _sos_high(fc: float, sr: int = SR, order: int = 2) -> np.ndarray:
    fc = float(np.clip(fc, 20.0, sr * 0.45))
    return signal.butter(order, fc / (sr * 0.5), btype="high", output="sos")


def _sos_band(f1: float, f2: float, sr: int = SR, order: int = 2) -> np.ndarray:
    f1 = float(np.clip(f1, 20.0, sr * 0.45))
    f2 = float(np.clip(f2, f1 * 1.05, sr * 0.48))
    return signal.butter(order, [f1 / (sr * 0.5), f2 / (sr * 0.5)], btype="band", output="sos")


def lowpass(x: np.ndarray, fc: float, sr: int = SR, order: int = 2) -> np.ndarray:
    return signal.sosfilt(_sos_low(fc, sr, order), x)


def highpass(x: np.ndarray, fc: float, sr: int = SR, order: int = 2) -> np.ndarray:
    return signal.sosfilt(_sos_high(fc, sr, order), x)


def bandpass(x: np.ndarray, f1: float, f2: float, sr: int = SR, order: int = 2) -> np.ndarray:
    return signal.sosfilt(_sos_band(f1, f2, sr, order), x)


def peaking(x: np.ndarray, fc: float, gain_db: float, q: float = 1.2, sr: int = SR) -> np.ndarray:
    b, a = signal.iirpeak(fc / (sr * 0.5), q, gain_db)
    return signal.lfilter(b, a, x)


def onepole_lp(x: np.ndarray, cutoff, sr: int = SR, slope: int = 2) -> np.ndarray:
    """一阶低通;cutoff 可以是标量或逐采样曲线(按块近似,用于扫频)。"""
    n = len(x)
    if np.isscalar(cutoff):
        a = math.exp(-2.0 * math.pi * float(cutoff) / sr)
        b, den = [1.0 - a], [1.0, -a]
        y = signal.lfilter(b, den, x)
        for _ in range(slope - 1):
            y = signal.lfilter(b, den, y)
        return y
    cutoff = np.asarray(cutoff, dtype=np.float64)
    bl = 4096
    out = np.empty(n)
    zi = np.zeros(1)
    zi2 = np.zeros(1)
    for k in range(0, n, bl):
        e = min(n, k + bl)
        fc = float(np.mean(cutoff[k:e]))
        a = math.exp(-2.0 * math.pi * max(fc, 20.0) / sr)
        b, den = [1.0 - a], [1.0, -a]
        seg, zi = signal.lfilter(b, den, x[k:e], zi=zi)
        for _ in range(slope - 1):
            seg, zi2 = signal.lfilter(b, den, seg, zi=zi2)
        out[k:e] = seg
    return out


def pink_noise(n: int, rng: np.random.Generator) -> np.ndarray:
    """Paul Kellet 近似 1/f 粉噪。"""
    b = [0.049922035, -0.095993537, 0.050612699, -0.004408786]
    a = [1.0, -2.494956002, 2.017265875, -0.522189400]
    return signal.lfilter(b, a, rng.standard_normal(n))


def modal_ir(sr: int, freqs, taus, gains) -> np.ndarray:
    """若干衰减共振模态叠加成的脉冲响应(用于鼓腔 / 木质共鸣)。"""
    n = int(max(taus) * sr * 5.0) + 64
    t = np.arange(n) / sr
    ir = np.zeros(n)
    for f, tau, g in zip(freqs, taus, gains):
        ir += g * np.exp(-t / max(tau, 1e-4)) * np.sin(2.0 * math.pi * f * t)
    ir[0] = 0.0
    return ir


def conv(x: np.ndarray, ir: np.ndarray) -> np.ndarray:
    if len(ir) == 0 or len(x) == 0:
        return np.zeros(len(x))
    y = signal.fftconvolve(x, ir, mode="full")[: len(x)]
    return y


# ================================================================= 混响空间
def _comb(x: np.ndarray, D: int, g: float) -> np.ndarray:
    """带 2 抽头阻尼的梳状反馈滤波(分块并行,等价于 y=x+g/2*(y[n-D]+y[n-D-1]))。"""
    n = len(x)
    D = max(int(D), 4)
    off = D + 2
    y = np.zeros(n + off + 2)
    B = int(max(4, min(1024, D // 2)))
    for k in range(0, n, B):
        e = min(n, k + B)
        a = y[off + k - D: off + e - D]
        b = y[off + k - D - 1: off + e - D - 1]
        seg = x[k:e] + 0.5 * g * (a + b)
        y[off + k: off + e] = seg
    return y[off: off + n]


def _allpass(x: np.ndarray, D: int, g: float) -> np.ndarray:
    """Schroeder 全通: y = -g*x + x[n-D] + g*y[n-D]。"""
    n = len(x)
    D = max(int(D), 4)
    off = D + 2
    xp = np.concatenate([np.zeros(D), x])
    y = np.zeros(n + off + 2)
    B = int(max(4, min(1024, D // 2)))
    for k in range(0, n, B):
        e = min(n, k + B)
        seg = -g * x[k:e] + xp[k:e] + g * y[off + k - D: off + e - D]
        y[off + k: off + e] = seg
    return y[off: off + n]


def schroeder_reverb(x: np.ndarray, sr: int = SR, wet: float = 0.35,
                     room: float = 0.86, spread: int = 0) -> np.ndarray:
    """4 梳状 + 2 全通的 Schroeder 混响(立体声由左右微延时差产生)。"""
    scale = sr / 44100.0
    comb_d = [int(round(d * scale)) + spread for d in (1557, 1617, 1491, 1422)]
    ap_d = [int(round(d * scale)) + spread for d in (225, 556)]
    y = np.zeros(len(x))
    for d in comb_d:
        y += _comb(x, d, room)
    y /= len(comb_d)
    for d in ap_d:
        y = _allpass(y, d, 0.5)
    y = highpass(y, 170.0, sr, 1)
    y = lowpass(y, 5200.0, sr, 2)
    return y * wet


def make_hall_ir(sr: int, dur: float = 2.8, seed_tag: int = 77,
                 damp_start: float = 9000.0, damp_end: float = 1400.0,
                 pre_delay: float = 0.018) -> np.ndarray:
    """合成山谷/洞窟脉冲响应:早期梳状反射 + 指数衰减扩散尾,高频随时间变暗。"""
    rng = rng_for(seed_tag)
    n = int(dur * sr)
    t = np.arange(n) / sr
    pre = int(pre_delay * sr)
    decay = 2.6
    tail = pink_noise(n, rng) * np.exp(-t / decay)
    # 频率依赖衰减:起音明亮,尾音转暗
    fc = np.linspace(damp_start, damp_end, n)
    tail = onepole_lp(tail, fc, sr, slope=2)
    tail /= np.max(np.abs(tail)) + 1e-9
    # 早期反射(山谷回声)
    early = [(0.031, 0.52), (0.047, 0.40), (0.071, 0.33), (0.101, 0.27),
             (0.137, 0.21), (0.181, 0.17), (0.233, 0.13), (0.297, 0.10),
             (0.371, 0.075), (0.463, 0.055)]
    ir = tail.copy()
    for d, g in early:
        i = pre + int(d * sr)
        if i < n:
            ir[i] += g * (1.0 if rng.random() > 0.5 else -1.0)
    ir[:pre] = 0.0
    ir = highpass(ir, 110.0, sr, 2)
    ir[0] = 0.0
    return ir


# ================================================================= 音色 1:古琴
def karplus_strong(freq_curve: np.ndarray, exc: np.ndarray, damp: float,
                   tone: float = 0.5, sr: int = SR) -> np.ndarray:
    """Karplus-Strong 物理弦模型:低通反馈延迟线,支持缓变延迟长度(吟猱滑音)。"""
    n = len(freq_curve)
    D = sr / np.maximum(freq_curve, 30.0) - 0.5      # 补偿 2 抽头带来的 0.5 采样群延迟
    Dmin = float(D.min())
    Dmax = float(D.max())
    B = int(max(4, min(64, Dmin * 0.5)))
    off = int(Dmax) + 4
    buf = np.zeros(off + n + 4)
    d0 = int(round(float(D[0])))
    buf[off - d0: off - d0 + len(exc)] = exc
    for k in range(0, n, B):
        e = min(n, k + B)
        jj = np.arange(k, e, dtype=np.float64) - D[k:e]
        j0 = np.floor(jj).astype(np.int64)
        frac = jj - j0
        i0 = off + j0
        a = buf[i0] * (1.0 - frac) + buf[i0 + 1] * frac
        b = buf[i0 - 1] * (1.0 - frac) + buf[i0] * frac
        buf[off + k: off + e] = (tone * a + (1.0 - tone) * b) * damp
    return buf[off: off + n]


def pitch_curve(n: int, f0: float, f1: float | None = None, glide_t: float = 0.30,
                vib_rate: float = 5.1, vib_depth: float = 0.008,
                vib_delay: float = 0.18, rock: float = 0.0,
                sr: int = SR) -> np.ndarray:
    """基频曲线:起音滑音 + 颤音 + (可选)吟猱式摇指。"""
    t = np.arange(n) / sr
    f = np.full(n, float(f0))
    if f1 is not None and abs(f1 - f0) > 1e-6:
        g = smoothstep(t / max(glide_t, 1e-3))
        f = f0 + (f1 - f0) * g
    ramp = smoothstep((t - vib_delay) / 0.35)
    f = f * (1.0 + vib_depth * ramp * np.sin(2.0 * math.pi * vib_rate * t))
    if rock > 0.0:
        f = f * (1.0 + rock * np.exp(-t / 0.85) * np.sin(2.0 * math.pi * 4.2 * t + 0.7))
    return f


def guqin_note(f0: float, dur: float, seed_tag: int, bright: float = 0.5,
               f1: float | None = None, glide_t: float = 0.30,
               decay_db: float = 46.0, tone: float = 0.5, sr: int = SR,
               vib_depth: float = 0.007, rock: float = 0.006,
               finger_noise: bool = True) -> np.ndarray:
    """古琴拨弦:KS 弦模型 + 泛音亮度 + 吟猱滑音 + 琴体共鸣。"""
    rng = rng_for(seed_tag)
    n = max(int(dur * sr), 64)
    f = pitch_curve(n, f0, f1, glide_t, vib_depth=vib_depth, rock=rock, sr=sr)
    D0 = sr / f0
    exc_len = max(8, int(D0 * (1.0 if bright < 0.75 else 0.5)))
    exc = rng.standard_normal(exc_len)
    # 起音亮点控制
    exc = lowpass(exc, min(f0 * (5.0 + 10.0 * bright), sr * 0.42), sr, 2)
    if bright > 0.72:
        exc = exc - lowpass(exc, 900.0, sr, 2)
    # 极短渐入/渐出,避免激励本身产生 click
    ai = max(2, int(0.0006 * sr))
    exc[:ai] *= smoothstep(np.arange(ai) / ai)
    ao = max(2, int(0.003 * sr))
    exc[-ao:] *= smoothstep(np.arange(ao)[::-1] / ao)
    # 循环衰减:让基频在 dur 秒内衰减 decay_db
    ntrips = dur * sr / max(D0, 1.0)
    damp = float(np.clip(10.0 ** (-decay_db / 20.0 / max(ntrips, 1.0)), 0.90, 0.99995))
    y = karplus_strong(f, exc, damp, tone=tone, sr=sr)
    # 琴体(木板)共鸣
    y = peaking(y, 196.0, 4.0, 1.1, sr)
    y = peaking(y, 430.0, 3.0, 1.4, sr)
    y = highpass(y, 70.0, sr, 1)
    # 按弦/吟猱的指甲摩擦
    if finger_noise:
        fl = max(1, int(0.09 * sr))
        fn = bandpass(rng.standard_normal(fl), 1400.0, 4200.0, sr, 2)
        fn *= np.exp(-np.arange(fl) / (0.018 * sr)) * (0.5 + 0.5 * smoothstep(np.arange(fl) / fl))
        y[:fl] += fn * 0.035
    return fade_edges(y, 0.002, 0.06)


# ================================================================= 音色 2:箫
def xiao_note(freq_curve: np.ndarray, dur: float, seed_tag: int, breath: float = 0.30,
              bright: float = 0.35, vib_rate: float = 4.8, vib_depth: float = 0.006,
              attack: float = 0.10, release: float = 0.28, sr: int = SR) -> np.ndarray:
    """箫:基频 + 少量奇次谐波 + 带通噪声气声 + 慢颤音。"""
    rng = rng_for(seed_tag)
    n = len(freq_curve)
    t = np.arange(n) / sr
    # 慢颤音
    vib = smoothstep(t / 0.25)
    f = freq_curve * (1.0 + vib_depth * vib * np.sin(2.0 * math.pi * vib_rate * t + 0.4))
    phase = 2.0 * math.pi * np.cumsum(f) / sr
    amps = [1.0, 0.30, 0.24, 0.13, 0.11, 0.06, 0.045]
    y = np.zeros(n)
    for k, a in enumerate(amps, start=1):
        det = 1.0 + (rng.random() - 0.5) * 0.0016 * k
        y += a * np.sin(k * phase * det + rng.random() * 2.0 * math.pi)
    y /= 1.7
    # 气声
    noise = pink_noise(n, rng)
    air = bandpass(noise, 700.0, 2600.0 + 1800.0 * bright, sr, 2) * 0.9
    air += bandpass(noise, 3200.0, 8200.0, sr, 2) * (0.35 + 0.5 * bright)
    y += air * (breath * 0.16)
    # 包络
    env = np.ones(n)
    ai = max(2, int(attack * sr))
    env[:ai] = smoothstep(np.arange(ai) / ai)
    ri = max(2, int(release * sr))
    env[-ri:] *= smoothstep(np.arange(ri)[::-1] / ri)
    y *= env
    y = peaking(y, 1150.0, 3.0, 1.0, sr)
    y = highpass(y, 150.0, sr, 1)
    return fade_edges(y, 0.004, 0.06)


def flute_phrase(notes, sr: int = SR, **kw) -> np.ndarray:
    """把 (起音, 时值, 频率) 序列拼成一条单音旋律(带轻微滑音)。"""
    total = int(max(n[0] + n[1] for n in notes) * sr) + sr
    out = np.zeros(total)
    for i, (t0, dur, f0) in enumerate(notes):
        f1 = notes[i + 1][2] if i + 1 < len(notes) else f0
        n = int(dur * sr)
        fc = pitch_curve(n, f0, f1, glide_t=min(0.16, dur * 0.35),
                         vib_rate=kw.get("vib_rate", 4.8),
                         vib_depth=kw.get("vib_depth", 0.006), sr=sr)
        v = xiao_note(fc, dur, 300 + i, breath=kw.get("breath", 0.3),
                      bright=kw.get("bright", 0.35), sr=sr,
                      attack=kw.get("attack", 0.10), release=kw.get("release", 0.28))
        add_at(out, v, t0)
    return out


# ================================================================= 音色 3:二胡
def erhu_note(freq_curve: np.ndarray, dur: float, seed_tag: int, n_harm: int = 22,
              bow: float = 0.22, vib_depth: float = 0.016, vib_rate: float = 5.2,
              attack: float = 0.14, release: float = 0.30, sr: int = SR) -> np.ndarray:
    """二胡:锯齿近似(谐波叠加)+ 弓压噪声 + 揉音颤音。"""
    rng = rng_for(seed_tag)
    n = len(freq_curve)
    t = np.arange(n) / sr
    vib = smoothstep((t - 0.12) / 0.5)
    f = freq_curve * (1.0 + vib_depth * vib * np.sin(2.0 * math.pi * vib_rate * t))
    phase = 2.0 * math.pi * np.cumsum(f) / sr
    y = np.zeros(n)
    # 三个微微失谐的锯齿层
    for layer, det in enumerate((-0.0011, 0.0, 0.0013)):
        yl = np.zeros(n)
        for k in range(1, n_harm + 1):
            amp = (1.0 / k) ** 0.88
            # 弓压使中高频(1.5k-4k)更突出
            fk = f0k = freq_curve[0] * k
            if 1400.0 < fk < 4200.0:
                amp *= 1.9
            elif fk > 4200.0:
                amp *= 0.55
            yl += amp * np.sin(k * phase * (1.0 + det) + rng.random() * 0.4)
        y += yl / 3.0
    y *= 0.28
    # 弓压噪声
    nz = bandpass(rng.standard_normal(n), 1500.0, 6200.0, sr, 2)
    y += nz * bow * 0.10
    env = np.ones(n)
    ai = max(2, int(attack * sr))
    env[:ai] = smoothstep(np.arange(ai) / ai)
    ri = max(2, int(release * sr))
    env[-ri:] *= smoothstep(np.arange(ri)[::-1] / ri)
    y *= env
    y = peaking(y, 430.0, 5.0, 1.3, sr)
    y = peaking(y, 1650.0, 4.0, 1.5, sr)
    y = highpass(y, 120.0, sr, 1)
    return fade_edges(y, 0.006, 0.08)


# ================================================================= 音色 4:中国大鼓
def drum_hit(seed_tag: int, f_start: float = 205.0, f_end: float = 64.0,
             dur: float = 1.05, bright: float = 0.5, sr: int = SR) -> np.ndarray:
    """大鼓:膜振音高下扫 + 噪声瞬态 + 鼓腔共振(衰减共振峰)。"""
    rng = rng_for(seed_tag)
    n = int(dur * sr)
    t = np.arange(n) / sr
    # 膜振:音高快速下扫
    f = f_end + (f_start - f_end) * np.exp(-t / 0.042)
    mem = np.sin(2.0 * math.pi * np.cumsum(f) / sr) * np.exp(-t / 0.30)
    f2 = f_end * 2.05 + (f_start * 1.55 - f_end * 2.05) * np.exp(-t / 0.028)
    mem2 = 0.32 * np.sin(2.0 * math.pi * np.cumsum(f2) / sr) * np.exp(-t / 0.085)
    # 鼓皮击打瞬态
    click = bandpass(rng.standard_normal(n), 1100.0 + 900.0 * bright, 6500.0, sr, 2)
    click *= np.exp(-t / (0.009 + 0.006 * (1.0 - bright))) * 0.55
    # 鼓腔共振
    ex = click * 2.4 + mem * 0.35
    body = np.zeros(n)
    modes = [(165.0, 0.40, 0.85), (243.0, 0.32, 0.55), (355.0, 0.23, 0.38),
             (521.0, 0.15, 0.22), (742.0, 0.09, 0.12)]
    for f0, tau, g in modes:
        body += conv(ex, modal_ir(sr, [f0], [tau], [g]))
    y = mem * 1.18 + mem2 + click * 0.9 + body * 0.42
    return fade_edges(y, 0.0015, 0.05)


def battle_drum(seed_tag: int, dur: float = 0.55, sr: int = SR) -> np.ndarray:
    """战鼓:更亮、更短、带鼓皮沙沙。"""
    y = drum_hit(seed_tag, f_start=320.0, f_end=92.0, dur=dur, bright=0.9, sr=sr)
    rng = rng_for(seed_tag + 500)
    n = len(y)
    t = np.arange(n) / sr
    skin = bandpass(rng.standard_normal(n), 2200.0, 8200.0, sr, 2)
    skin *= np.exp(-t / 0.035) * 0.30
    return fade_edges(y + skin, 0.0012, 0.04)


# ================================================================= 音色 5:管弦乐
def string_stack(freq_curve: np.ndarray, dur: float, seed_tag: int, n_harm: int = 24,
                  swell: float = 0.55, detune: float = 0.0016, sr: int = SR) -> np.ndarray:
    """弦乐:失谐锯齿谐波堆叠,各泛音带独立起音(亮度随时间包络)+ 弓弦摩擦噪声。"""
    rng = rng_for(seed_tag)
    n = len(freq_curve)
    t = np.arange(n) / sr
    phase = 2.0 * math.pi * np.cumsum(freq_curve) / sr
    y = np.zeros(n)
    for layer in range(3):
        det = detune * (layer - 1)
        for k in range(1, n_harm + 1):
            amp = (1.0 / k) ** 0.80
            # 高次泛音起音更快、衰减更快 -> 自然的"绽放"
            ta = 0.06 + 0.9 / (1.0 + 0.55 * k)
            td = 0.9 + 2.2 / (1.0 + 0.35 * k)
            e = (1.0 - np.exp(-t / ta)) * np.exp(-t / max(td, 0.2))
            y += amp * e * np.sin(k * phase * (1.0 + det) + rng.random() * 0.5)
    y /= 4.0
    # 弓弦摩擦噪声:给弦乐空气感与高频细节
    bow = bandpass(rng.standard_normal(n), 2200.0, 9000.0, sr, 2)
    bow *= (1.0 - np.exp(-t / 0.35)) * np.exp(-t / 3.0)
    y += bow * 0.055
    y *= swell
    return y


def strings_chord(freqs, dur: float, seed_tag: int, swell: float = 0.6,
                   sr: int = SR) -> np.ndarray:
    n = int(dur * sr)
    total = np.zeros(n)
    for i, f0 in enumerate(freqs):
        t = np.arange(n) / sr
        vib = smoothstep((t - 0.4) / 1.2)
        fc = f0 * (1.0 + 0.004 * vib * np.sin(2.0 * math.pi * (4.6 + 0.2 * i) * t))
        v = string_stack(fc, dur, seed_tag + i, swell=swell, sr=sr)
        env = np.ones(n)
        ai = max(2, int(0.30 * sr))
        env[:ai] = smoothstep(np.arange(ai) / ai)
        ri = max(2, int(0.5 * sr))
        env[-ri:] *= smoothstep(np.arange(ri)[::-1] / ri)
        total += v * env
    return total


def horn_note(freq_curve: np.ndarray, dur: float, seed_tag: int, n_harm: int = 14,
              sr: int = SR) -> np.ndarray:
    """管乐/铜管主旋律:谐波堆叠 + 强低通 + 共振峰,音色浑厚。"""
    rng = rng_for(seed_tag)
    n = len(freq_curve)
    t = np.arange(n) / sr
    phase = 2.0 * math.pi * np.cumsum(freq_curve) / sr
    y = np.zeros(n)
    for k in range(1, n_harm + 1):
        amp = (1.0 / k) ** 0.8 * (1.0 if k % 2 == 1 else 0.72)
        ta = 0.05 + 0.30 / (1.0 + 0.6 * k)
        e = (1.0 - np.exp(-t / ta)) * np.exp(-t / 12.0)
        y += amp * e * np.sin(k * phase + rng.random() * 0.3)
    y /= 2.4
    y = lowpass(y, 2600.0, sr, 2)
    y = peaking(y, 900.0, 5.0, 1.0, sr)
    y = peaking(y, 1800.0, 3.0, 1.2, sr)
    env = np.ones(n)
    ai = max(2, int(0.07 * sr))
    env[:ai] = smoothstep(np.arange(ai) / ai)
    ri = max(2, int(0.20 * sr))
    env[-ri:] *= smoothstep(np.arange(ri)[::-1] / ri)
    return (y * env) * 0.55


def bell_note(f0: float, dur: float, seed_tag: int, sr: int = SR) -> np.ndarray:
    """编钟:非谐分音(钟体模式) + 击打瞬态。"""
    rng = rng_for(seed_tag)
    n = int(dur * sr)
    t = np.arange(n) / sr
    ratios = [1.0, 2.02, 2.76, 4.08, 5.40, 8.93]
    amps = [1.0, 0.42, 0.55, 0.22, 0.30, 0.12]
    taus = [4.6, 2.6, 3.1, 1.6, 1.9, 0.9]
    y = np.zeros(n)
    for r, a, tau in zip(ratios, amps, taus):
        y += a * np.exp(-t / tau) * np.sin(2.0 * math.pi * f0 * r * t + rng.random() * 0.4)
    strike = bandpass(rng.standard_normal(n), 900.0, 6500.0, sr, 2) * np.exp(-t / 0.006) * 0.20
    y = y * 0.32 + strike
    return fade_edges(y, 0.0015, 0.08)


# ================================================================= 音色 6:龙吟
def dragon_roar(freq_curve: np.ndarray, dur: float, seed_tag: int,
                 ratio_curve: np.ndarray | None = None, index: float = 11.0,
                 sr: int = SR) -> np.ndarray:
    """龙吟:低频 FM(载波 55-110Hz,调制比 0.3-1.2)+ 共振峰滤波 + 喉音粗糙噪声。"""
    rng = rng_for(seed_tag)
    n = len(freq_curve)
    t = np.arange(n) / sr
    if ratio_curve is None:
        ratio_curve = np.linspace(0.35, 1.15, n)
    fc = freq_curve
    phase = 2.0 * math.pi * np.cumsum(fc) / sr
    mod = np.sin(ratio_curve * phase + rng.random() * 6.28)
    # 调制指数抖动 -> 喉音的粗糙感
    idx = index * (0.55 + 0.45 * np.sin(2.0 * math.pi * 9.3 * t + 0.8)) \
        * (0.7 + 0.3 * np.sin(2.0 * math.pi * 3.1 * t))
    y = np.sin(phase + idx * mod)
    # 共振峰(喉腔)
    y = peaking(y, 190.0, 9.0, 1.6, sr)
    y = peaking(y, 470.0, 7.0, 1.8, sr)
    y = peaking(y, 1150.0, 4.0, 2.0, sr)
    y = lowpass(y, 3200.0, sr, 2)
    # 粗糙噪声(喉音摩擦)
    rough = bandpass(rng.standard_normal(n), 110.0, 900.0, sr, 2)
    rough *= 0.5 + 0.5 * np.sin(2.0 * math.pi * 11.0 * t + 1.1)
    y += rough * 0.42
    # 气息高频
    y += bandpass(rng.standard_normal(n), 2600.0, 7000.0, sr, 2) * 0.035
    env = np.ones(n)
    ai = max(2, int(0.34 * sr))
    env[:ai] = smoothstep(np.arange(ai) / ai)
    ri = max(2, int(0.55 * sr))
    env[-ri:] *= smoothstep(np.arange(ri)[::-1] / ri)
    y *= env
    return fade_edges(y, 0.02, 0.10)


# ================================================================= 音效
def sfx_drip(seed_tag: int, sr: int = SR) -> np.ndarray:
    """水滴:正弦快速下滑 + 尾部上挑 + 短促瞬态。"""
    rng = rng_for(seed_tag)
    dur = 0.30
    n = int(dur * sr)
    t = np.arange(n) / sr
    f = 1750.0 * np.exp(-t / 0.030) + 420.0
    f = f * (1.0 + 1.5 * smoothstep((t - 0.16) / 0.09))   # 尾音上挑
    y = np.sin(2.0 * math.pi * np.cumsum(f) / sr)
    y *= np.exp(-t / 0.075) * 0.8
    y += bandpass(rng.standard_normal(n), 1800.0, 7000.0, sr, 2) * np.exp(-t / 0.004) * 0.18
    return fade_edges(y, 0.0008, 0.03)


def sfx_water(seed_tag: int, dur: float = 2.4, sr: int = SR) -> np.ndarray:
    """水波扩散:滤波噪声渐入渐出 + 梳状微调。"""
    rng = rng_for(seed_tag)
    n = int(dur * sr)
    t = np.arange(n) / sr
    nz = pink_noise(n, rng)
    fc = 620.0 + 1500.0 * np.sin(math.pi * np.clip(t / dur, 0, 1)) ** 1.5
    y = onepole_lp(nz, fc, sr, slope=2)
    y = bandpass(y, 240.0, 4200.0, sr, 2)
    env = smoothstep(t / 0.30) * smoothstep((dur - t) / 0.9)
    y *= env * 0.9
    return fade_edges(y, 0.05, 0.15)


def sfx_wind(seed_tag: int, dur: float = 3.2, sr: int = SR) -> np.ndarray:
    """风/云雾穿行:带通噪声 + 缓慢 LFO(中心频率与增益)。"""
    rng = rng_for(seed_tag)
    n = int(dur * sr)
    t = np.arange(n) / sr
    nz = pink_noise(n, rng)
    lfo = 0.5 + 0.5 * np.sin(2.0 * math.pi * (0.16 + 0.05 * rng.random()) * t + rng.random() * 6.28)
    fc = 420.0 + 1500.0 * lfo
    y = onepole_lp(nz, fc, sr, slope=2)
    y = bandpass(y, 180.0, 3600.0, sr, 2)
    y *= 0.55 + 0.45 * np.sin(2.0 * math.pi * 0.21 * t + 1.7)
    y += bandpass(rng.standard_normal(n), 900.0, 5200.0, sr, 2) * 0.25 * lfo
    env = smoothstep(t / 0.45) * smoothstep((dur - t) / 0.7)
    return fade_edges(y * env, 0.08, 0.2)


def sfx_scales(seed_tag: int, sr: int = SR) -> np.ndarray:
    """鳞片掠过:高频共振簇,极短衰减。"""
    rng = rng_for(seed_tag)
    dur = 0.22
    n = int(dur * sr)
    t = np.arange(n) / sr
    ex = bandpass(rng.standard_normal(n), 3000.0, 11000.0, sr, 2)
    ex *= np.exp(-t / 0.0025)
    y = np.zeros(n)
    for _ in range(int(rng.integers(4, 7))):
        f0 = float(rng.uniform(4200.0, 9200.0))
        tau = float(rng.uniform(0.010, 0.030))
        y += conv(ex, modal_ir(sr, [f0], [tau], [float(rng.uniform(0.5, 1.0))]))
    y *= 0.55
    return fade_edges(y, 0.0008, 0.02)


def sfx_brush(seed_tag: int, dur: float = 1.5, sr: int = SR) -> np.ndarray:
    """毛笔在宣纸摩擦:颗粒噪声 + 梳状调制。"""
    rng = rng_for(seed_tag)
    n = int(dur * sr)
    t = np.arange(n) / sr
    grains = np.zeros(n)
    n_grain = int(dur * 320)
    for _ in range(n_grain):
        pos = int(rng.random() * (n - 400))
        L = int(rng.uniform(0.002, 0.009) * sr)
        g = rng.standard_normal(L) * rng.uniform(0.4, 1.0)
        grains[pos:pos + L] += g
    grains = bandpass(grains, 1600.0, 7800.0, sr, 2)
    grains *= 0.35
    # 纸面梳状共振
    for d, g in ((0.00083, 0.5), (0.00131, 0.36), (0.00217, 0.24)):
        dd = int(d * sr)
        grains = grains + g * np.concatenate([np.zeros(dd), grains[:-dd]])
    env = smoothstep(t / 0.12) * smoothstep((dur - t) / 0.35)
    y = grains * env * 0.55
    return fade_edges(y, 0.04, 0.10)


def sfx_seal(seed_tag: int, sr: int = SR) -> np.ndarray:
    """印章落下:极短瞬态 + 木质共振 + 低频砰。"""
    rng = rng_for(seed_tag)
    dur = 0.75
    n = int(dur * sr)
    t = np.arange(n) / sr
    click = bandpass(rng.standard_normal(n), 700.0, 7200.0, sr, 2)
    click *= np.exp(-t / 0.0035) * 0.75
    wood = np.zeros(n)
    for f0, tau, g in ((520.0, 0.10, 0.55), (880.0, 0.07, 0.38), (1480.0, 0.045, 0.22)):
        wood += conv(click, modal_ir(sr, [f0], [tau], [g]))
    f = 92.0 * np.exp(-t / 0.055) + 41.0
    boom = np.sin(2.0 * math.pi * np.cumsum(f) / sr) * np.exp(-t / 0.13) * 0.55
    y = click + wood * 0.55 + boom
    return fade_edges(y, 0.0006, 0.04)


def sfx_sub_drop(seed_tag: int, sr: int = SR) -> np.ndarray:
    """次低频正弦下扫(冲击)。"""
    dur = 0.95
    n = int(dur * sr)
    t = np.arange(n) / sr
    f = 96.0 * np.exp(-t / 0.16) + 30.0
    y = np.sin(2.0 * math.pi * np.cumsum(f) / sr)
    y += 0.22 * np.sin(2.0 * math.pi * np.cumsum(f * 2.0) / sr)
    y *= np.exp(-t / 0.20) * 0.85
    return fade_edges(y, 0.003, 0.06)


def crane_call(f0: float, dur: float, seed_tag: int, sr: int = SR) -> np.ndarray:
    """仙鹤鸣叫:高调哨音,快速上扬后回落并带颤音。"""
    rng = rng_for(seed_tag)
    n = int(dur * sr)
    t = np.arange(n) / sr
    up = smoothstep(t / 0.12)
    down = smoothstep((t - dur * 0.45) / (dur * 0.5))
    f = f0 * (1.0 + 0.28 * up) * (1.0 - 0.30 * down)
    f *= 1.0 + 0.018 * np.sin(2.0 * math.pi * 17.0 * t)
    y = np.sin(2.0 * math.pi * np.cumsum(f) / sr)
    y += 0.18 * np.sin(2.0 * math.pi * 2.0 * np.cumsum(f) / sr + 0.6)
    y = bandpass(y, 700.0, 5200.0, sr, 2)
    env = smoothstep(t / 0.05) * smoothstep((dur - t) / 0.18)
    y *= env * 0.55
    return fade_edges(y, 0.004, 0.05)


# ================================================================= 编曲
def build() -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """返回 (dry 单声道, 混响湿声 L/R, 原始总线统计)。"""
    dry = np.zeros(NFRAMES)
    busses: dict[str, np.ndarray] = {}

    # ------------------------------------------------ 第一幕 0-3s 墨滴入水
    g = np.zeros(NFRAMES)
    add_at(g, guqin_note(D5, 3.6, 11, bright=0.88, f1=D5 * 1.012, glide_t=0.55,
                          decay_db=44.0, tone=0.62, rock=0.010), 0.02, 0.95)
    add_at(g, guqin_note(D4, 2.6, 12, bright=0.45, f1=D4 * 0.985, glide_t=0.45,
                          decay_db=50.0, tone=0.50, rock=0.008), 1.55, 0.62)
    add_at(g, guqin_note(A4, 2.2, 13, bright=0.55, f1=A4 * 1.02, glide_t=0.30,
                          decay_db=52.0, tone=0.55, rock=0.007), 2.30, 0.50)
    busses["guqin"] = g
    add_at(dry, g, 0.0, 0.72)

    busses["drip"] = np.zeros(NFRAMES)
    add_at(busses["drip"], sfx_drip(21), 0.28, 0.85)
    add_at(busses["drip"], sfx_drip(22), 2.62, 0.28)
    add_at(dry, busses["drip"], 0.0, 0.70)

    busses["water"] = np.zeros(NFRAMES)
    add_at(busses["water"], sfx_water(31, 2.6), 0.35, 0.85)
    add_at(busses["water"], sfx_water(32, 1.6), 1.85, 0.45)
    add_at(dry, busses["water"], 0.0, 0.40)

    # ------------------------------------------------ 第二幕 3-5s 墨化天地
    xiao = np.zeros(NFRAMES)
    add_at(xiao, flute_phrase([(3.06, 1.25, D4), (4.28, 1.45, Fs4)], bright=0.30,
                              breath=0.34, vib_depth=0.0055), 0.0, 0.95)
    add_at(xiao, flute_phrase([(5.10, 1.05, A4)], bright=0.35, breath=0.30), 0.0, 0.80)
    busses["xiao"] = xiao
    add_at(dry, xiao, 0.0, 0.62)

    cranes = np.zeros(NFRAMES)
    add_at(cranes, crane_call(1180.0, 0.52, 41), 3.52, 0.70)
    add_at(cranes, crane_call(1320.0, 0.44, 42), 4.14, 0.58)
    add_at(cranes, crane_call(1080.0, 0.50, 43), 4.72, 0.52)
    busses["crane"] = cranes
    add_at(dry, cranes, 0.0, 0.30)

    # ------------------------------------------------ 第三幕 5-8s 墨龙腾空
    drum = np.zeros(NFRAMES)
    for i, (t0, tag, g_) in enumerate([(5.00, 51, 1.0), (5.72, 52, 0.78),
                                       (6.40, 53, 0.70), (6.95, 54, 0.62),
                                       (7.38, 55, 0.50), (7.66, 56, 0.40),
                                       (7.86, 57, 0.34)]):
        add_at(drum, drum_hit(tag, dur=1.15, bright=0.45), t0, g_)
    for i, t0 in enumerate((7.42, 7.56, 7.70, 7.82)):
        add_at(drum, battle_drum(60 + i, 0.42), t0, 0.30)
    busses["drum"] = drum

    erhu = np.zeros(NFRAMES)
    add_at(erhu, erhu_note(pitch_curve(int(2.6 * SR), D4, D4 * 1.06, 1.1), 2.6, 71,
                            bow=0.26, vib_depth=0.017), 5.55, 0.80)
    busses["erhu"] = erhu

    orch = np.zeros(NFRAMES)
    add_at(orch, strings_chord([D4, A4, Fs5], 3.1, 81, swell=0.55), 5.60, 0.62)
    add_at(orch, strings_chord([D4, A4, D5, Fs5], 2.0, 83, swell=0.62), 7.10, 0.72)

    # ------------------------------------------------ 第四幕 8-9s 穿云入雾(收束)
    # 低通扫频 + 音量下沉
    n_suck = int(1.15 * SR)
    t_s = np.arange(n_suck) / SR
    fc_s = 5200.0 * np.exp(-t_s / 0.28) + 420.0
    suck = onepole_lp(orch[0:n_suck], fc_s, SR, slope=2)
    orch[0:n_suck] = suck
    dip = 1.0 - 0.88 * smoothstep(t_s / 0.22)
    orch[0:n_suck] *= dip
    busses["orch"] = orch

    wind = np.zeros(NFRAMES)
    add_at(wind, sfx_wind(91, 1.15), 7.95, 1.0)
    add_at(wind, sfx_wind(92, 2.4), 9.40, 0.55)
    busses["wind"] = wind

    # ------------------------------------------------ 第五幕 9-12s 神龙迎面(高潮)
    for i, t0 in enumerate([9.00, 9.46, 9.82, 10.14, 10.44, 10.72, 10.98,
                            11.22, 11.44, 11.64, 11.80, 11.92]):
        add_at(drum, drum_hit(100 + i, dur=1.25, bright=0.6), t0, 0.95 - 0.02 * i)
    for i, t0 in enumerate((9.20, 9.60, 9.95, 10.26, 10.55, 10.82, 11.06,
                            11.28, 11.48, 11.66, 11.82)):
        add_at(drum, battle_drum(120 + i, 0.40), t0, 0.34)
    busses["drum"] = drum

    orch2 = np.zeros(NFRAMES)
    add_at(orch2, strings_chord([D4, A4, D5, Fs5], 2.0, 141, swell=0.75), 9.02, 1.00)
    add_at(orch2, strings_chord([A4, D5, Fs5, A5], 1.3, 143, swell=0.85), 10.60, 1.05)
    horn = np.zeros(NFRAMES)
    melody = [(9.10, 0.55, D4), (9.62, 0.48, A4), (10.06, 0.52, D5),
              (10.54, 0.46, Fs5), (10.96, 0.40, E5), (11.32, 0.72, D5)]
    for i, (t0, dur, f0) in enumerate(melody):
        f1 = melody[i + 1][2] if i + 1 < len(melody) else f0
        add_at(horn, horn_note(pitch_curve(int(dur * SR), f0, f1, 0.10), dur, 150 + i), t0, 0.9)
    busses["horn"] = horn
    busses["orch"] = orch + orch2

    # 龙吟
    roar = np.zeros(NFRAMES)
    n_roar = int(2.72 * SR)
    t_r = np.arange(n_roar) / SR
    f_roar = 92.0 - 24.0 * smoothstep(t_r / 1.1) + 30.0 * smoothstep((t_r - 1.55) / 1.1)
    ratio = 0.35 + 0.85 * smoothstep(t_r / 1.6)
    roar_buf = dragon_roar(f_roar, 2.72, 161, ratio_curve=ratio, index=13.0)
    # 11.5s 峰值:叠加一个更凶的短吼
    n_roar2 = int(0.95 * SR)
    t_r2 = np.arange(n_roar2) / SR
    f_roar2 = 118.0 - 46.0 * smoothstep(t_r2 / 0.5)
    roar2 = dragon_roar(f_roar2, 0.95, 162, index=17.0)
    add_at(roar, roar_buf, 9.22, 0.85)
    add_at(roar, roar2, 11.28, 0.95)
    busses["dragon"] = roar

    # ------------------------------------------------ 第六幕 12-14s 贴身穿行
    sub = np.zeros(NFRAMES)
    for i, t0 in enumerate((12.06, 12.72, 13.36)):
        add_at(sub, sfx_sub_drop(171 + i), t0, 0.85 - 0.1 * i)
    busses["sub"] = sub

    scales = np.zeros(NFRAMES)
    for i, t0 in enumerate((12.18, 12.52, 12.88, 13.18, 13.46, 13.70, 13.88)):
        add_at(scales, sfx_scales(181 + i), t0, 0.75 - 0.05 * i)
    busses["scales"] = scales

    # 高速气流呼啸(多普勒感:带通中心频率下扫)
    n_gust = int(1.95 * SR)
    t_g = np.arange(n_gust) / SR
    rng = rng_for(191)
    nz = pink_noise(n_gust, rng)
    fc_g = 3600.0 * np.exp(-t_g / 0.62) + 320.0
    gust = onepole_lp(nz, fc_g, SR, slope=2)
    gust = bandpass(gust, 220.0, 4200.0, SR, 2)
    gust *= np.exp(-t_g / 1.1) * 0.9
    gust += bandpass(rng.standard_normal(n_gust), 1400.0, 6500.0, SR, 2) * np.exp(-t_g / 0.8) * 0.22
    busses["gust"] = np.zeros(NFRAMES)
    add_at(busses["gust"], gust, 12.02, 1.0)

    # ------------------------------------------------ 第七幕 14-17s 游龙成圆
    orch3 = np.zeros(NFRAMES)
    add_at(orch3, strings_chord([D4, A4, D5, Fs5, A5], 3.2, 201, swell=0.7), 14.00, 0.95)
    add_at(orch3, strings_chord([A3, D4, Fs4, A4], 2.6, 203, swell=0.66), 15.30, 0.85)
    add_at(orch3, strings_chord([B3, D4, Fs4, B4], 2.2, 205, swell=0.6), 16.60, 0.72)
    busses["orch"] = busses["orch"] + orch3

    flute2 = np.zeros(NFRAMES)
    add_at(flute2, flute_phrase([(14.10, 1.10, A4), (15.35, 1.00, Fs5),
                                 (16.55, 1.05, E5)], bright=0.72, breath=0.22,
                                 vib_depth=0.008), 0.0, 0.62)
    busses["flute"] = flute2

    bells = np.zeros(NFRAMES)
    for i, (t0, f0, g_) in enumerate([(14.02, D5, 0.62), (14.70, A5, 0.48),
                                      (15.42, Fs5, 0.44), (16.30, D5 * 1.5, 0.40),
                                      (16.85, A4, 0.34)]):
        add_at(bells, bell_note(f0, 4.4, 211 + i), t0, g_)
    busses["bell"] = bells

    # ------------------------------------------------ 第八幕 17-20s 墨龙落印
    orch4 = np.zeros(NFRAMES)
    add_at(orch4, strings_chord([D4, A4, D5], 2.6, 221, swell=0.5), 17.00, 0.62)
    busses["orch"] = busses["orch"] + orch4

    brush = np.zeros(NFRAMES)
    add_at(brush, sfx_brush(231, 1.35), 17.20, 0.80)
    add_at(brush, sfx_brush(232, 0.42), 18.10, 0.55)
    busses["brush"] = brush

    seal = np.zeros(NFRAMES)
    add_at(seal, sfx_seal(241), 18.30, 1.0)
    busses["seal"] = seal

    final = np.zeros(NFRAMES)
    add_at(final, guqin_note(D4, 1.45, 251, bright=0.52, f1=D4 * 0.985, glide_t=0.25,
                              decay_db=64.0, tone=0.55, vib_depth=0.005,
                              rock=0.004, finger_noise=False), 18.46, 0.72)
    busses["final_qin"] = final

    # ------------------------------------------------ 汇总干声
    # 每条总线先做峰值归一,再用增益表控制各音色之间的平衡
    for k in list(busses.keys()):
        busses[k] = norm_peak(busses[k], 0.9)

    if DIAG:
        _segs = [(0, 3), (3, 5), (5, 8), (8, 9), (9, 12), (12, 14), (14, 17), (17, 20)]
        print("--- 各总线分段 RMS(dBFS) ---")
        for k, v in busses.items():
            row = " ".join(f"{dbfs(rms_of(v[int(a * SR):int(b * SR)])):6.1f}"
                           for a, b in _segs)
            print(f"  {k:<11s} {row}")

    gain_map = {
        "guqin": 0.62, "drip": 0.62, "water": 0.34, "xiao": 0.58, "crane": 0.26,
        "drum": 0.62, "erhu": 0.52, "orch": 0.50, "wind": 0.30, "horn": 0.40,
        "dragon": 0.72, "sub": 0.62, "scales": 0.44, "gust": 0.42, "flute": 0.44,
        "bell": 0.50, "brush": 0.40, "seal": 0.72, "final_qin": 0.62,
    }
    for k, v in busses.items():
        add_at(dry, v, 0.0, gain_map.get(k, 0.5))

    # ------------------------------------------------ 空间:Schroeder + 卷积
    space_bus = busses["xiao"] * 0.9 + busses["drum"] * 0.55 + busses["dragon"] * 0.85 \
        + busses["crane"] * 0.5 + busses["gust"] * 0.4 \
        + busses["guqin"] * 0.38 + busses["final_qin"] * 0.50
    space_bus = highpass(space_bus, 140.0, SR, 1)
    sch_l = schroeder_reverb(space_bus, SR, wet=1.0, room=0.87, spread=0)
    sch_r = schroeder_reverb(space_bus, SR, wet=1.0, room=0.87, spread=29)

    hall_bus = busses["orch"] * 0.9 + busses["bell"] * 0.85 + busses["horn"] * 0.7 \
        + busses["flute"] * 0.7 + busses["drum"] * 0.4
    ir_l = make_hall_ir(SR, 2.9, 77, 9000.0, 1300.0, 0.020)
    ir_r = make_hall_ir(SR, 2.9, 78, 8200.0, 1150.0, 0.031)
    hall_l = conv(hall_bus, ir_l) * 0.55
    hall_r = conv(hall_bus, ir_r) * 0.55

    wet_l = sch_l * 0.50 + hall_l * 0.75
    wet_r = sch_r * 0.50 + hall_r * 0.75

    stats = {k: dbfs(rms_of(v)) for k, v in busses.items()}
    return dry, wet_l, wet_r, stats


# ================================================================= 母带
# 目标分段 RMS(dBFS)——直接对应交付验收的能量形状
SECTION_BOUNDS = [(0.0, 3.0), (3.0, 5.0), (5.0, 8.0), (8.0, 9.0),
                  (9.0, 12.0), (12.0, 14.0), (14.0, 17.0), (17.0, 20.0)]
TARGET_SECTION_DB = [-31.0, -26.5, -21.0, -29.0, -15.5, -18.5, -19.5, -24.0]


def _pchip(t: np.ndarray, v: np.ndarray, n: int = NFRAMES) -> np.ndarray:
    """分段单调三次插值;结点区间之外保持端点值(不做外推)。"""
    from scipy.interpolate import PchipInterpolator
    tt = np.arange(n) / SR
    tt = np.clip(tt, float(t[0]), float(t[-1]))
    return PchipInterpolator(t, v)(tt)


def section_gain_db(measured_db) -> np.ndarray:
    """由各段实测 RMS 反推一条平滑的逐段电平修正曲线。"""
    req = np.array(TARGET_SECTION_DB) - np.asarray(measured_db, dtype=np.float64)
    mids = np.array([(a + b) * 0.5 for a, b in SECTION_BOUNDS])
    knots_t = np.concatenate([[0.0], mids, [20.0]])
    knots_v = np.concatenate([[req[0]], req, [req[-1]]])
    curve = _pchip(knots_t, knots_v)
    return gaussian_filter1d(curve, 0.04 * SR)


def ending_mute_db() -> np.ndarray:
    """结尾余音自然衰减到近乎静音(19.7s 后低于 -60 dBFS)。"""
    t = np.array([18.90, 19.35, 19.60, 19.80, 19.95, 20.00])
    v = np.array([0.0, -10.0, -26.0, -48.0, -72.0, -95.0])
    return _pchip(t, v)


def soft_compress(st: np.ndarray, thr_frac: float = 0.45, ratio: float = 2.2) -> np.ndarray:
    """链接式软压缩(只压顶端),用于收紧鼓点/龙吟的峰均比,不加噪声。"""
    peak = float(np.max(np.abs(st)))
    if peak <= 0.0:
        return st
    thr = peak * thr_frac
    a = np.max(np.abs(st), axis=0)          # 左右取最大值 -> 链接增益
    over = np.maximum(a - thr, 0.0)
    s = smoothstep(np.clip(over / (0.35 * thr), 0.0, 1.0))
    gr = over * (1.0 - 1.0 / ratio) / np.maximum(a, 1e-9) * s
    return st * (1.0 - gr)[None, :]


def master(dry: np.ndarray, wet_l: np.ndarray, wet_r: np.ndarray,
           iterations: int = 6) -> np.ndarray:
    """迭代把各段 RMS 拉目标值,再叠加结尾静音斜坡。"""
    g_db = np.zeros(NFRAMES)
    g = np.ones(NFRAMES)
    # 预缩放到合理起始电平,避免迭代增益被限幅
    ref = stereoize(dry, wet_l, wet_r).mean(axis=0)
    pre = 10.0 ** ((-20.0 - dbfs(rms_of(ref))) / 20.0)
    dry = dry * pre
    wet_l = wet_l * pre
    wet_r = wet_r * pre
    # 先做一次链接式软压缩,收紧峰均比
    comp = soft_compress(stereoize(dry, wet_l, wet_r))
    c_mid = comp.mean(axis=0)
    c_side = 0.5 * (comp[0] - comp[1])
    dry = c_mid
    wet_l = c_side
    wet_r = -c_side
    for _ in range(iterations):
        st = stereoize(dry * g, wet_l * g, wet_r * g)
        mono = st.mean(axis=0)
        meas = [dbfs(rms_of(mono[int(a * SR):int(b * SR)])) for a, b in SECTION_BOUNDS]
        step = section_gain_db(meas)
        g_db = g_db + step
        g_db = np.clip(g_db, -60.0, 60.0)
        g = 10.0 ** (g_db / 20.0)
    st = stereoize(dry * g, wet_l * g, wet_r * g)
    mute = 10.0 ** (ending_mute_db() / 20.0)
    return st * mute


def stereoize(dry: np.ndarray, wl: np.ndarray, wr: np.ndarray):
    """中/侧调整:低频保持单声道,中高频做少量展宽 + 极短延时差。"""
    d = 11  # ~0.23ms 的 Haas 微差
    wl = np.concatenate([wl[d:], np.zeros(d)])
    wr = np.concatenate([wr[d:], np.zeros(d)])
    mid = 0.5 * (dry + wl) + 0.5 * (dry + wr)
    side = 0.5 * ((dry + wl) - (dry + wr))
    side_hp = side - onepole_lp(side, 320.0, SR, slope=2)
    side_hp *= 0.52
    left = mid + side_hp
    right = mid - side_hp
    return np.stack([left, right])


def write_wav(path: str, stereo: np.ndarray, sr: int = SR) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    data = np.clip(stereo, -1.0, 1.0)
    pcm = np.round(data.T.reshape(-1) * 32767.0).astype("<i2")
    with wave.open(path, "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())


def segment_table(stereo: np.ndarray) -> list[tuple[str, float, float]]:
    mono = stereo.mean(axis=0)
    segs = [("0-3s 墨滴入水", 0.0, 3.0), ("3-5s 墨化天地", 3.0, 5.0),
            ("5-8s 墨龙腾空", 5.0, 8.0), ("8-9s 穿云入雾", 8.0, 9.0),
            ("9-12s 神龙迎面", 9.0, 12.0), ("12-14s 贴身穿行", 12.0, 14.0),
            ("14-17s 游龙成圆", 14.0, 17.0), ("17-20s 墨龙落印", 17.0, 20.0)]
    out = []
    for name, a, b in segs:
        seg = mono[int(a * SR):int(b * SR)]
        out.append((name, dbfs(rms_of(seg)), dbfs(float(np.max(np.abs(seg))))))
    return out


def draw_waveform(path: str, stereo: np.ndarray) -> None:
    """用 PIL 手绘波形图 + 分段电平柱状图,便于人工检查。"""
    from PIL import Image, ImageDraw
    W, H = 1600, 560
    img = Image.new("RGB", (W, H), (243, 238, 226))
    dr = ImageDraw.Draw(img)
    mono = stereo.mean(axis=0)
    # 上半:波形包络
    top, hgt = 40, 240
    midy = top + hgt // 2
    dr.line([(0, midy), (W, midy)], fill=(214, 205, 186))
    cols = W
    per = max(1, len(mono) // cols)
    n_env = min(cols, len(mono) // per)
    env = np.empty((n_env, 2))
    for i in range(n_env):
        seg = mono[i * per:(i + 1) * per]
        env[i, 0] = seg.min()
        env[i, 1] = seg.max()
    scale = (hgt / 2 - 6) / max(np.max(np.abs(mono)), 1e-9)
    for i in range(n_env):
        x = i * (W / n_env)
        y0 = midy - env[i, 1] * scale
        y1 = midy - env[i, 0] * scale
        dr.line([(x, y0), (x, max(y1, y0 + 1))], fill=(26, 24, 22))
    # 下半:分段 RMS 柱
    base_y = H - 40
    top_y = 360
    segs = [(0, 3), (3, 5), (5, 8), (8, 9), (9, 12), (12, 14), (14, 17), (17, 20)]
    vals = [dbfs(rms_of(mono[int(a * SR):int(b * SR)])) for a, b in segs]
    lo, hi = min(vals) - 2.0, max(vals) + 2.0
    for (a, b), v in zip(segs, vals):
        x0 = a / 20.0 * W + 3
        x1 = b / 20.0 * W - 3
        y = base_y - (v - lo) / (hi - lo) * (base_y - top_y)
        dr.rectangle([x0, y, x1, base_y], fill=(70, 62, 54))
        dr.text((x0 + 4, base_y + 8), f"{a}-{b}s {v:.1f}", fill=(60, 54, 48))
    # 时间刻度
    for s in range(0, 21, 2):
        x = s / 20.0 * W
        dr.line([(x, top - 14), (x, top - 6)], fill=(120, 112, 100))
    dr.text((8, 12), "Mo Long / Ink Dragon - 20s master (mono envelope + segment RMS dBFS)",
           fill=(40, 36, 32))
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    img.save(path)


# ================================================================= main
def main() -> int:
    ap = argparse.ArgumentParser(description="合成《墨龙》古风配乐与音效")
    ap.add_argument("--out", default=DEFAULT_OUT, help="输出 WAV 路径")
    ap.add_argument("--png", default=REF_PNG, help="输出波形图路径")
    ap.add_argument("--diag", action="store_true", help="打印各总线分段电平")
    args = ap.parse_args()

    global DIAG
    DIAG = args.diag

    np.random.seed(SEED)
    dry, wet_l, wet_r, bus_stats = build()

    stereo = master(dry, wet_l, wet_r)

    # 直流去除
    stereo -= stereo.mean(axis=1, keepdims=True)
    # 全局淡入淡出
    fi = int(0.030 * SR)
    stereo[:, :fi] *= smoothstep(np.arange(fi) / fi)
    fo = int(0.30 * SR)
    stereo[:, -fo:] *= smoothstep(np.arange(fo)[::-1] / fo)

    # 峰值归一(不超过 -1 dBFS)
    peak = float(np.max(np.abs(stereo)))
    peak_db = dbfs(peak)
    target = PEAK_CEIL_DBFS - 0.2
    if abs(peak_db - target) > 0.05:
        stereo *= (10.0 ** ((target - peak_db) / 20.0))
        peak = float(np.max(np.abs(stereo)))
        peak_db = dbfs(peak)

    out_path = os.path.abspath(args.out)
    write_wav(out_path, stereo, SR)
    draw_waveform(os.path.abspath(args.png), stereo)

    mono = stereo.mean(axis=0)
    with wave.open(out_path, "rb") as w:
        n_ch, sw, sr, n_fr = w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes()

    print("=" * 62)
    print("《墨龙》配乐与音效合成完成")
    print("=" * 62)
    print(f"WAV 路径      : {out_path}")
    print(f"波形图        : {os.path.abspath(args.png)}")
    print(f"采样率/声道   : {sr} Hz / {n_ch} ch (sampwidth={sw * 8} bit)")
    print(f"帧数/时长     : {n_fr} / {n_fr / sr:.6f} s")
    print(f"峰值          : {dbfs(float(np.max(np.abs(stereo)))):.2f} dBFS  "
          f"(上限 {PEAK_CEIL_DBFS:.1f} dBFS)")
    print(f"整体 RMS      : {dbfs(rms_of(mono)):.2f} dBFS")
    print(f"直流偏置      : L={stereo[0].mean():+.2e} R={stereo[1].mean():+.2e}")
    print("-" * 62)
    print("分段 RMS:")
    for name, r, p in segment_table(stereo):
        print(f"  {name:<16s} RMS {r:7.2f} dBFS   峰值 {p:7.2f} dBFS")
    print("-" * 62)
    print("末段检查: 19.70-20.00s RMS = "
          f"{dbfs(rms_of(mono[int(19.70 * SR):])):.2f} dBFS")
    sat = int(np.sum(np.abs(stereo) >= 0.999))
    print(f"近削波样本数  : {sat}")
    print("总线 RMS 参考 : " + "  ".join(f"{k}={v:.1f}" for k, v in bus_stats.items()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
