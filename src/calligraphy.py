"""结尾毛笔书法「墨」「龙」与朱砂印章。

笔画全部为手工矢量路径(局部坐标 0..1,y 向下),逐笔渲染:
起笔重、行笔提按、收笔出锋,配合飞白与洇墨。
"""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw

from .ink import (Canvas, catmull_rom, ink_alpha, mask_from_polys,
                  mask_from_polys_alpha, normals_of, stroke_poly)
from .palette import CINNABAR, CINNABAR_DEEP, INK, INK_SOFT

# 笔画格式: {"pts": [...], "w": [(t, 相对宽度), ...]}
# 相对宽度以字框宽度的比例表示(1.0 = 极粗)。

STROKES_MO = [
    # —— 上部「黑」:框
    {"pts": [(0.135, 0.075), (0.128, 0.18), (0.132, 0.30)],
     "w": [(0, 0.030), (0.5, 0.022), (1, 0.026)]},
    {"pts": [(0.135, 0.070), (0.40, 0.058), (0.66, 0.062), (0.775, 0.070),
             (0.785, 0.17), (0.775, 0.295)],
     "w": [(0, 0.026), (0.55, 0.030), (1, 0.030)]},
    {"pts": [(0.132, 0.298), (0.40, 0.305), (0.62, 0.300), (0.775, 0.296)],
     "w": [(0, 0.022), (0.5, 0.026), (1, 0.026)]},
    {"pts": [(0.455, 0.055), (0.452, 0.17), (0.458, 0.30)],
     "w": [(0, 0.020), (0.5, 0.026), (1, 0.024)]},
    # 框内两点
    {"pts": [(0.235, 0.115), (0.275, 0.165), (0.305, 0.215)],
     "w": [(0, 0.014), (0.6, 0.024), (1, 0.006)]},
    {"pts": [(0.575, 0.115), (0.615, 0.165), (0.650, 0.215)],
     "w": [(0, 0.014), (0.6, 0.024), (1, 0.006)]},
    # —— 中部:土
    {"pts": [(0.075, 0.365), (0.30, 0.372), (0.55, 0.368), (0.845, 0.362)],
     "w": [(0, 0.022), (0.4, 0.034), (1, 0.030)]},
    {"pts": [(0.455, 0.295), (0.452, 0.36), (0.458, 0.445)],
     "w": [(0, 0.022), (0.5, 0.028), (1, 0.022)]},
    # —— 灬(四点)
    {"pts": [(0.140, 0.442), (0.165, 0.480), (0.185, 0.520)],
     "w": [(0, 0.016), (0.55, 0.026), (1, 0.005)]},
    {"pts": [(0.318, 0.448), (0.340, 0.485), (0.358, 0.525)],
     "w": [(0, 0.016), (0.55, 0.026), (1, 0.005)]},
    {"pts": [(0.545, 0.448), (0.565, 0.485), (0.582, 0.525)],
     "w": [(0, 0.016), (0.55, 0.026), (1, 0.005)]},
    {"pts": [(0.740, 0.442), (0.762, 0.480), (0.782, 0.518)],
     "w": [(0, 0.016), (0.55, 0.026), (1, 0.005)]},
    # —— 下部「土」(墨)
    {"pts": [(0.170, 0.590), (0.36, 0.596), (0.56, 0.592), (0.720, 0.586)],
     "w": [(0, 0.022), (0.45, 0.030), (1, 0.026)]},
    {"pts": [(0.455, 0.545), (0.452, 0.65), (0.458, 0.745)],
     "w": [(0, 0.022), (0.5, 0.028), (1, 0.024)]},
    {"pts": [(0.065, 0.762), (0.32, 0.752), (0.60, 0.752), (0.865, 0.745)],
     "w": [(0, 0.024), (0.35, 0.040), (0.8, 0.034), (1, 0.020)]},
]

STROKES_LONG = [
    # 1. 横(上横,起笔略顿,右端出锋)
    {"pts": [(0.045, 0.345), (0.30, 0.320), (0.58, 0.300), (0.885, 0.278)],
     "w": [(0, 0.026), (0.35, 0.040), (0.8, 0.046), (1, 0.030)]},
    # 2. 长撇(自上而下,笔锋出尖)
    {"pts": [(0.455, 0.020), (0.430, 0.170), (0.350, 0.330), (0.230, 0.500),
             (0.100, 0.640), (0.020, 0.720)],
     "w": [(0, 0.030), (0.18, 0.056), (0.5, 0.038), (0.82, 0.018), (1, 0.003)]},
    # 3. 竖弯钩
    {"pts": [(0.600, 0.285), (0.605, 0.420), (0.618, 0.545), (0.680, 0.630),
             (0.790, 0.655), (0.880, 0.610), (0.905, 0.520)],
     "w": [(0, 0.026), (0.35, 0.038), (0.7, 0.044), (1, 0.008)]},
    # 4. 短撇
    {"pts": [(0.880, 0.235), (0.780, 0.330), (0.660, 0.420), (0.575, 0.480)],
     "w": [(0, 0.030), (0.4, 0.034), (1, 0.006)]},
    # 5. 点(右上)
    {"pts": [(0.700, 0.105), (0.760, 0.155), (0.790, 0.205)],
     "w": [(0, 0.010), (0.45, 0.030), (1, 0.006)]},
]


def _stroke_geometry(stroke: dict, size: float, offset=(0.0, 0.0), samples: int = 48):
    """返回 (多边形, 宽度序列)。"""
    pts = np.asarray(stroke["pts"], dtype=np.float32)
    pts = catmull_rom(pts, n_per_seg=max(4, samples // max(len(pts) - 1, 1)))
    ts = np.linspace(0.0, 1.0, len(pts))
    wk = np.asarray(stroke["w"], dtype=np.float32)
    widths = np.interp(ts, wk[:, 0], wk[:, 1]) * size
    poly_pts = pts * size + np.asarray(offset, dtype=np.float32)[None, :]
    nrm = normals_of(poly_pts)
    left = poly_pts + nrm * widths[:, None]
    right = poly_pts - nrm * widths[:, None]
    return np.vstack([left, right[::-1]]), widths


def render_calligraphy(canvas: Canvas, bank, progress: float,
                       centre=(0.5, 0.5), block: float = 1500.0,
                       seed: int = 21) -> None:
    """绘制竖排「墨」「龙」,progress 为整体显现进度 0..1。"""
    W, H = canvas.w, canvas.h
    size = block
    total_strokes = len(STROKES_MO) + len(STROKES_LONG)
    # 布局:竖排,墨在上、龙在下,整体在 centre 处垂直居中
    gap = size * 0.22
    top_y = centre[1] * H - (2.0 * size + gap) * 0.5

    idx = 0
    for chars, base_y in ((STROKES_MO, top_y), (STROKES_LONG, top_y + size + gap)):
        for stroke in chars:
            appear = idx / max(total_strokes - 1, 1)
            a = np.clip((progress - appear * 0.82) / 0.16, 0.0, 1.0)
            idx += 1
            if a <= 0.005:
                continue
            offset = (centre[0] * W - size * 0.5, base_y)
            poly, _ = _stroke_geometry(stroke, size, offset)
            mask, bbox = mask_from_polys(W, H, [poly])
            if mask.size == 0:
                continue
            ink = ink_alpha(mask, bank, seed=seed + idx, tone=0.30, bleed=0.45,
                            edge=0.55, dry=0.30, streak_dir=(1.0, 0.25),
                            streak_scale=(1.0, 20.0), res_div=2)
            # 书写顺序感:笔锋处墨更浓
            canvas.composite(INK, ink * a * 0.98, bbox)
            canvas.composite(INK_SOFT, np.clip(ink - 0.62, 0, 1) * 0.4 * a, bbox)


def render_seal(canvas: Canvas, bank, progress: float, anchor=(0.72, 0.80),
                size: float = 210.0, seed: int = 33) -> None:
    """朱砂篆刻印章(朱文:红边白底,印文阳刻)。"""
    W, H = canvas.w, canvas.h
    a = np.clip((progress - 0.80) / 0.09, 0.0, 1.0)
    if a <= 0.005:
        return
    cx = anchor[0] * W
    cy = anchor[1] * H
    s = size
    t = s * 0.055
    x0 = max(0, int(cx - s) - 4); y0 = max(0, int(cy - s) - 4)
    x1 = min(W, int(cx + s) + 5); y1 = min(H, int(cy + s) + 5)
    if x1 - x0 < 4 or y1 - y0 < 4:
        return
    img = Image.new("L", (x1 - x0, y1 - y0), 0)
    d = ImageDraw.Draw(img)

    def rect(cx0, cy0, cx1, cy1, val):
        d.rectangle([cx0 - x0, cy0 - y0, cx1 - x0, cy1 - y0], fill=val)

    # 外框红 + 内框挖白
    rect(cx - s / 2, cy - s / 2, cx + s / 2, cy + s / 2, 255)
    rect(cx - s / 2 + t, cy - s / 2 + t, cx + s / 2 - t, cy + s / 2 - t, 0)
    # 印文:抽象篆刻旋纹(方折线条,阳刻红)
    u = s * 0.26
    for poly in _seal_marks(cx, cy, u):
        d.polygon([(p[0] - x0, p[1] - y0) for p in poly], fill=255)
    mask = np.asarray(img, np.float32) / 255.0
    a_ink = ink_alpha(mask, bank, seed=seed, tone=0.25, bleed=0.30, edge=0.30, res_div=2)
    canvas.composite(CINNABAR, a_ink * a * 0.95, (x0, y0, x1, y1))
    canvas.composite(CINNABAR_DEEP, np.clip(a_ink - 0.65, 0, 1) * 0.6 * a, (x0, y0, x1, y1))


def _seal_marks(cx: float, cy: float, u: float):
    """印章内部的方折纹样(抽象篆意,非文字)。"""
    h = u * 0.30
    marks = []
    # 左上:回字旋
    x0, y0 = cx - u * 0.62, cy - u * 0.62
    marks.append([(x0, y0), (x0 + u * 0.52, y0), (x0 + u * 0.52, y0 + h),
                  (x0 + h, y0 + h), (x0 + h, y0 + u * 0.52), (x0 + u * 0.52, y0 + u * 0.52),
                  (x0 + u * 0.52, y0 + u * 0.52), (x0, y0 + u * 0.52)])
    # 右上:折角
    x1, y1 = cx + u * 0.10, cy - u * 0.62
    marks.append([(x1, y1), (x1 + u * 0.52, y1), (x1 + u * 0.52, y1 + h),
                  (x1 + u * 0.20, y1 + h), (x1 + u * 0.20, y1 + u * 0.52),
                  (x1, y1 + u * 0.52)])
    # 左下:斜折
    x2, y2 = cx - u * 0.62, cy + u * 0.10
    marks.append([(x2, y2), (x2 + u * 0.52, y2), (x2 + u * 0.52, y2 + h),
                  (x2 + u * 0.20, y2 + h), (x2 + u * 0.20, y2 + u * 0.52),
                  (x2, y2 + u * 0.52)])
    # 右下:点与横
    x3, y3 = cx + u * 0.10, cy + u * 0.10
    marks.append([(x3, y3), (x3 + u * 0.52, y3), (x3 + u * 0.52, y3 + h),
                  (x3, y3 + h)])
    marks.append([(x3 + u * 0.12, y3 + u * 0.42), (x3 + u * 0.40, y3 + u * 0.42),
                  (x3 + u * 0.40, y3 + u * 0.54), (x3 + u * 0.12, y3 + u * 0.54)])
    return marks
