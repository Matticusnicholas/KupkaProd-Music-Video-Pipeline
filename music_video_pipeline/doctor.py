"""
Environment doctor — checks the external services and tools this app needs
but can't bundle into the Python venv (ComfyUI + GPU, Ollama, ffmpeg, optional
Python extras), and prints clear, actionable guidance.

Run it standalone:

    python -m music_video_pipeline.doctor

start.bat runs it automatically before the GUI so a fresh machine sees exactly
what still needs installing.
"""

from __future__ import annotations

import shutil
import socket
import sys
from importlib.util import find_spec

from . import config

OK = "[ OK ]"
WARN = "[WARN]"
MISS = "[MISS]"


def _check_socket(host_port: str, timeout: float = 1.5) -> bool:
    """True if we can open a TCP connection to host:port."""
    try:
        host, _, port = host_port.partition(":")
        with socket.create_connection((host or "127.0.0.1", int(port or 80)),
                                      timeout=timeout):
            return True
    except Exception:
        return False


def _check_http(url: str, timeout: float = 2.0) -> bool:
    try:
        import requests
        requests.get(url, timeout=timeout)
        return True
    except Exception:
        return False


def _module(name: str) -> bool:
    try:
        return find_spec(name) is not None
    except Exception:
        return False


def run() -> int:
    """Print a diagnostic report. Returns the count of hard-missing essentials."""
    print("=" * 60)
    print(" KupkaProd Music Video Pipeline — environment doctor")
    print("=" * 60)

    missing_essential = 0

    # ---- Python ----
    print(f"{OK} Python {sys.version.split()[0]} ({sys.executable})")

    # ---- Core Python deps (installed by requirements.txt) ----
    for mod, label in [("numpy", "numpy"), ("requests", "requests"),
                       ("librosa", "librosa (audio analysis)"),
                       ("soundfile", "soundfile")]:
        if _module(mod):
            print(f"{OK} {label}")
        else:
            print(f"{MISS} {label} — run: pip install -r requirements.txt")
            missing_essential += 1

    # ---- Optional Python extras ----
    if _module("faster_whisper"):
        print(f"{OK} faster-whisper (auto lyric transcription)")
    else:
        print(f"{WARN} faster-whisper not installed — auto-transcription off; "
              f"you can still drop a lyrics .txt into the project input/ folder")

    if _module("chromadb") and _module("sentence_transformers"):
        print(f"{OK} film-school RAG extras (chromadb + sentence-transformers)")
    else:
        print(f"{WARN} film-school RAG extras absent — cinematography context "
              f"is skipped (optional). Enable with: "
              f"pip install -r requirements-optional.txt")

    # ---- ffmpeg ----
    ff = config.FFMPEG_PATH
    if ff and (ff != "ffmpeg" or shutil.which("ffmpeg")):
        print(f"{OK} ffmpeg ({ff if ff != 'ffmpeg' else shutil.which('ffmpeg')})")
    else:
        print(f"{MISS} ffmpeg not found — needed for assembly/export. Install it "
              f"(https://www.gyan.dev/ffmpeg/builds/) and add to PATH, or point "
              f"comfyui_root at a ComfyUI that bundles it.")
        missing_essential += 1

    # ---- Ollama (local LLM) ----
    ollama = config.get("ollama_host", "http://localhost:11434")
    if _check_http(ollama):
        print(f"{OK} Ollama reachable ({ollama})")
    else:
        print(f"{WARN} Ollama not reachable at {ollama} — needed for local "
              f"creative direction unless you use OpenRouter. Install from "
              f"https://ollama.com and `ollama pull {config.get('ollama_model_creative')}`")

    # ---- ComfyUI (image/video gen) ----
    comfy = config.get("comfyui_host", "127.0.0.1:8188")
    if _check_socket(comfy):
        print(f"{OK} ComfyUI reachable ({comfy})")
    else:
        root = config.get("comfyui_root") or "(not set / not auto-detected)"
        print(f"{WARN} ComfyUI not reachable at {comfy} — needed for keyframes "
              f"and video. comfyui_root = {root}. Start ComfyUI, or set its path "
              f"in the GUI. (Requires an NVIDIA GPU + the LTX / Z-Image / Flux "
              f"models for the features that use them.)")

    # ---- OpenRouter key (optional cloud LLM/image) ----
    if config.get("openrouter_api_key"):
        print(f"{OK} OpenRouter API key present")
    else:
        print(f"{WARN} No OpenRouter key — set OPENROUTER_API_KEY env var or enter "
              f"it in the GUI to use cloud models (e.g. Grok, Gemini image).")

    print("-" * 60)
    if missing_essential:
        print(f" {missing_essential} essential item(s) missing — see [MISS] lines above.")
    else:
        print(" Core environment looks good. [WARN] items are optional/feature-gated.")
    print("=" * 60)
    return missing_essential


if __name__ == "__main__":
    raise SystemExit(0 if run() == 0 else 1)
