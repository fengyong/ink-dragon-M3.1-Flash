"""成片验收:规格校验 + 抽帧目视检查素材导出。"""
from __future__ import annotations

import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(HERE, "out", "molong_4k60.mp4")
CHECK_TIMES = [0.6, 2.1, 3.9, 6.2, 8.5, 11.5, 13.0, 15.5, 18.5, 19.9]


def probe(path: str) -> dict:
    out = subprocess.run(["ffprobe", "-v", "error", "-print_format", "json",
                          "-show_format", "-show_streams", path],
                         capture_output=True, text=True, check=True)
    return json.loads(out.stdout)


def main() -> int:
    info = probe(OUT)
    v = next(s for s in info["streams"] if s["codec_type"] == "video")
    a = next((s for s in info["streams"] if s["codec_type"] == "audio"), None)
    dur = float(info["format"]["duration"])
    fps = eval(v["r_frame_rate"])  # noqa: S307
    print(f"容器      : {info['format']['format_name']}")
    print(f"分辨率    : {v['width']}x{v['height']}  (比例 {v['width']/v['height']:.4f})")
    print(f"帧率      : {v['r_frame_rate']} = {fps:.3f} fps")
    print(f"帧数      : {v.get('nb_frames', '?')}  时长 {dur:.3f}s")
    print(f"视频编码  : {v['codec_name']} / {v.get('pix_fmt')} / "
          f"{info['format']['bit_rate']} bps 总码率")
    if a:
        print(f"音频      : {a['codec_name']} {a['sample_rate']}Hz "
              f"{a['channels']}ch  {a.get('sample_fmt','')}")
    else:
        print("音频      : ✗ 缺失")
    size = os.path.getsize(OUT) / 1e6
    print(f"文件大小  : {size:.1f} MB")

    ok = True
    checks = [
        ("分辨率 3840x2160", v["width"] == 3840 and v["height"] == 2160),
        ("比例 16:9", abs(v["width"] / v["height"] - 16 / 9) < 1e-6),
        ("帧率 60fps", abs(fps - 60.0) < 1e-6),
        ("时长 20.000s", abs(dur - 20.0) < 0.05),
        ("含音频轨", a is not None),
    ]
    for name, passed in checks:
        print(f"  [{'✓' if passed else '✗'}] {name}")
        ok &= passed

    # 导出抽帧检查图
    chk = os.path.join(HERE, "out", "check")
    os.makedirs(chk, exist_ok=True)
    for t in CHECK_TIMES:
        subprocess.run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                        "-ss", str(t), "-i", OUT, "-frames:v", "1",
                        os.path.join(chk, f"t{t:04.1f}.png")], check=True)
    print(f"抽帧检查图已导出到 {chk}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
