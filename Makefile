PY := .venv/bin/python
QUALITY ?= final
WORKERS ?= 8
FRAMES  ?= assets/frames
AUDIO   ?= assets/audio/molong.wav
OUT     ?= out/molong_4k60.mp4

.PHONY: all env audio preview draft final build probe keyframes clean

all: audio final build probe

env:
	python3 -m venv .venv
	.venv/bin/pip install -r requirements.txt

audio:
	$(PY) src/audio.py

preview:
	$(PY) -m src.render --quality preview --stride 1 --workers $(WORKERS) --out assets/frames_preview
	ffmpeg -y -hide_banner -loglevel error -framerate 60 -i assets/frames_preview/frame_%05d.png \
	  -c:v libx264 -preset veryfast -crf 20 -pix_fmt yuv420p out/preview_960.mp4

draft:
	$(PY) -m src.render --quality draft --workers $(WORKERS) --out assets/frames_draft

final:
	$(PY) -m src.render --quality final --workers $(WORKERS) --out $(FRAMES)

build:
	$(PY) -m src.build --frames $(FRAMES) --audio $(AUDIO) --out $(OUT)

probe:
	$(PY) -m src.build --probe-only --out $(OUT)

keyframes:
	@mkdir -p assets/frames_key
	@for i in $$(seq 0 30 1199); do \
	  printf -v n "%05d" $$i; \
	  cp assets/frames/frame_$$n.png assets/frames_key/$$n.png 2>/dev/null || true; \
	done
	@echo "关键帧已导出到 assets/frames_key/"

clean:
	rm -rf assets/frames assets/frames_preview assets/frames_draft assets/cache
