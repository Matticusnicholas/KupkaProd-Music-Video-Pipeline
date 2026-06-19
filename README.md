# KupkaProd Music Video Pipeline — Portable

AI-assisted music video production. Provide a song (+ optional lyrics / creative
direction) and the pipeline builds a finished video: keyframes → motion clips
(LTX 2.3 ia2v) → assembled with your master audio.

This is the **portable fork** — no Python pre-install required and no API keys
baked in.

## Quick start

1. Double-click **`start.bat`**.

That's it. On first run it will (with an internet connection):

- download **uv** (a ~30MB tool) into `tools/`,
- have uv fetch **Python 3.11** automatically (you don't need Python installed),
- create a `.venv` and install dependencies,
- run an **environment doctor** that reports what's ready and what's missing,
- launch the GUI.

Later runs skip straight to the doctor + GUI.

## What `start.bat` can't install for you

The Python app is self-contained, but the heavy media features rely on external
software that can't live inside a venv. The doctor will flag whatever's missing:

| Feature | Needs | Notes |
|---|---|---|
| Keyframes + video | **ComfyUI** + an **NVIDIA GPU** + models | LTX 2.3, Z-Image Turbo, optionally Flux 2 / Flux.1 Kontext |
| Local creative direction | **Ollama** + a model | or skip it and use OpenRouter (cloud) |
| Assembly / export | **ffmpeg** | on PATH, or bundled with ComfyUI |
| Auto lyric transcription | bundled (faster-whisper) | or just drop a lyrics `.txt` into the project's `input/` |

ComfyUI is auto-detected in common locations (`C:\ComfyUI`, `~/ComfyUI`, …). If
yours lives elsewhere, set its path in the GUI.

## API keys (none are shipped)

To use cloud models (e.g. Grok text, Gemini image via OpenRouter), provide a key
either way:

- set an environment variable before launching: `OPENROUTER_API_KEY=...`, **or**
- enter it in the GUI (stored in `user_settings.json`, which ships blank).

## Optional: film-school RAG

Cinematography context can be injected into prompts. It needs heavier libraries
(`sentence-transformers` + `chromadb`, which pull in PyTorch), so it's optional:

```
tools\uv.exe pip install -r requirements-optional.txt
```

The app runs fine without it — that context is simply skipped.

## Cross-platform note

`start.bat` targets Windows. The Python code itself is OS-agnostic; on macOS /
Linux you can run it manually:

```
uv venv --python 3.11 && uv pip install -r requirements.txt
uv run python -m music_video_pipeline --gui
```

(ComfyUI/GPU acceleration availability varies by platform.)
