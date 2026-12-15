"""全局配置:画布尺寸、帧率、时长、渲染质量档位。

本项目所有视觉元素均为程序化生成,不做任何 AI 图片/视频生成调用。
"""
from __future__ import annotations

import os

# ---------------------------------------------------------------- 输出规格
WIDTH = 3840
HEIGHT = 2160
FPS = 60
DURATION = 20.0
TOTAL_FRAMES = int(round(FPS * DURATION))  # 1200

# ---------------------------------------------------------------- 质量档位
# preview : 960x540, 抽帧渲染, 用于快速迭代画面
# draft   : 1920x1080 全帧率
# final   : 3840x2160 全帧率
QUALITY = os.environ.get("INKDRAGON_QUALITY", "final")
QUALITY_SCALE = {"preview": 0.25, "draft": 0.5, "final": 1.0}
QUALITY_STRIDE = {"preview": 4, "draft": 1, "final": 1}

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ASSETS = os.path.join(PROJECT_ROOT, "assets")
FRAME_DIR = os.path.join(ASSETS, "frames")
AUDIO_DIR = os.path.join(ASSETS, "audio")
OUT_DIR = os.path.join(PROJECT_ROOT, "out")

# ---------------------------------------------------------------- 场景时间轴
# 九幕分镜(与设计稿一致,单位:秒)
ACTS = {
    "ink_fall": (0.00, 1.20),    # 第一幕 墨落无声
    "ink_world": (1.20, 3.00),   # 第二幕 墨化天地
    "mountains": (3.00, 4.80),   # 第三幕 山河初现
    "dragon_rise": (4.80, 7.70),  # 第四幕 墨龙腾空
    "through_cloud": (7.70, 9.20),  # 第五幕 穿云入雾
    "dragon_face": (9.20, 12.30),  # 第六幕 神龙迎面
    "flyby": (12.30, 13.80),    # 第七幕 贴身穿行
    "circle": (13.80, 16.90),   # 第八幕 游龙成圆
    "seal": (16.90, 20.00),     # 第九幕 墨龙落印
}

# ---------------------------------------------------------------- 随机种子
SEED = 20241215


def frame_size(quality: str | None = None) -> tuple[int, int]:
    q = quality or QUALITY
    s = QUALITY_SCALE[q]
    return int(round(WIDTH * s / 2) * 2), int(round(HEIGHT * s / 2) * 2)


def ensure_dirs() -> None:
    for d in (ASSETS, FRAME_DIR, AUDIO_DIR, OUT_DIR):
        os.makedirs(d, exist_ok=True)
