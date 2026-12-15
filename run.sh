#!/usr/bin/env bash
# 《墨龙》一键构建:合成音频 -> 渲染 -> 封装 -> 校验
set -euo pipefail
cd "$(dirname "$0")"
PY=.venv/bin/python
[ -d .venv ] || { python3 -m venv .venv; .venv/bin/pip install -q -r requirements.txt; }
$PY src/audio.py
$PY -m src.render --quality "${QUALITY:-final}" --workers "${WORKERS:-8}" --out assets/frames
$PY -m src.build --frames assets/frames --audio assets/audio/molong.wav --out out/molong_4k60.mp4
