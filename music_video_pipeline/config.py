"""
Centralised configuration for the Music Video Pipeline.

Loads user_settings.json from the package directory and exposes all
tuneable knobs as module-level constants.  Mirrors the KupkaProd config
pattern: defaults in code, overrides in JSON.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any, Dict

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PACKAGE_DIR = Path(__file__).resolve().parent
SETTINGS_PATH = PACKAGE_DIR / "user_settings.json"
DEFAULT_OUTPUT_DIR = PACKAGE_DIR / "output"

# ---------------------------------------------------------------------------
# Defaults (overridden by user_settings.json when present)
# ---------------------------------------------------------------------------
DEFAULTS: Dict[str, Any] = {
    # LLM
    "ollama_host": "http://localhost:11434",
    "ollama_model_creative": "gemma3:27b",
    "ollama_model_fast": "gemma3:4b",
    "llm_token_limit": 8192,
    "llm_context_size": 32768,
    "openrouter_enabled": False,
    "openrouter_api_key": "",
    "openrouter_model": "",

    # ComfyUI (for ia2v / image gen). Left blank by default so this fork is
    # device-agnostic — auto-detected at load time (see _autodetect_comfyui)
    # or set explicitly in the GUI / user_settings.json on each machine.
    "comfyui_host": "127.0.0.1:8188",
    "comfyui_root": "",
    "comfyui_launcher": "",

    # Audio analysis
    "audio_sample_rate": 22050,
    "beat_hop_length": 512,

    # Timeline
    "min_scene_duration": 2.0,
    "max_scene_duration": 30.0,
    "default_scene_duration": 8.0,
    "scene_duration_sweet_spot": 10.0,
    "target_fps": 24,

    # Image generation / selection
    "image_candidates_per_scene": 4,
    "image_eval_max_rounds": 2,
    "image_width": 1024,
    "image_height": 576,

    # Assembly
    "crossfade_duration": 0.3,
    "output_video_codec": "libx264",
    "output_audio_codec": "aac",
    "output_container": "mp4",

    # Pipeline behaviour
    "lazy_mode": False,
    "log_level": "INFO",

    # Clip extension modes (save image-gen credits + longer contiguous motion)
    # --------------------------------------------------------------------
    # extend_scene_mode: within a single scene, generate the clip as a chain
    #   of shorter chunks (extend_chunk_duration seconds each). Each chunk
    #   after the first uses the last frame of the previous chunk as its
    #   starting image. All chunks share the same scene prompt and are
    #   concatenated into the scene's final clip.
    #
    # continuous_video_mode: use ONE keyframe for the entire song. Scene 1
    #   uses its generated keyframe; scenes 2..N each start from the last
    #   frame of the previous scene's clip. image_ingest only runs for
    #   scene 1, so only 1 image-gen API call per project. Stackable with
    #   extend_scene_mode — each scene still gets chunked internally.
    #
    # extend_chunk_duration: target seconds per LTX call when chunking.
    #   Rounded to the nearest 8n+1 frame count at target_fps. 4.0s is a
    #   safe default that keeps LTX fast and memory-light.
    "extend_scene_mode": False,
    "continuous_video_mode": False,
    "extend_chunk_duration": 4.0,

    # Flux 2 keyframe pipeline with character references
    # --------------------------------------------------------------------
    # When use_flux2_keyframes is True and the project has at least one
    # character with generated reference images, image_ingest routes
    # keyframe generation through a Flux 2 workflow. Each scene's prompt
    # is fed into the Flux 2 model along with ReferenceLatent-chained
    # character reference images, so every scene shares a visually
    # consistent cast. The pre-stage ``character_setup`` generates the
    # reference images (via Z-Image Turbo OR OpenRouter image, whichever
    # is active) after creative_direction extracts the subject list.
    #
    # Flux 2 supports up to 10 reference images per generation (BFL
    # official spec) — flux2_max_refs_per_scene is hard-capped there.
    "use_flux2_keyframes": False,
    "flux2_unet_name": "flux2-dev-Q4_K_M.gguf",
    "flux2_clip_name": "mistral_3_small_flux2_bf16.safetensors",
    "flux2_vae_name": "flux2-vae.safetensors",
    "flux2_guidance": 4.0,
    "flux2_steps": 10,
    "flux2_sampler": "lcm",
    "flux2_ref_per_character": 3,
    "flux2_max_refs_per_scene": 10,

    # Flux.1 Kontext [dev] keyframe pipeline with character references
    # --------------------------------------------------------------------
    # Same character-reference machinery as Flux 2 (ReferenceLatent chaining)
    # but on the 12B Flux.1 Kontext model instead of the 32B Flux 2 — roughly
    # 2-3x faster keyframes for comparable identity-lock. When
    # use_flux_kontext_keyframes is True and the project has >=1 character
    # with reference images, image_ingest routes keyframes through it.
    #
    # Kontext caps usefully around 4 reference images per generation; beyond
    # that the context dilutes. flux_kontext_max_refs_per_scene defaults to 4.
    #
    # If both use_flux2_keyframes and use_flux_kontext_keyframes are on,
    # Kontext wins (it's the faster model).
    #
    # Required ComfyUI models (download into the noted folders):
    #   models/unet/      flux1-kontext-dev-Q4_K_M.gguf   (or a .safetensors)
    #   models/clip/      t5xxl_fp8_e4m3fn.safetensors  +  clip_l.safetensors
    #   models/vae/       ae.safetensors
    "use_flux_kontext_keyframes": False,
    "flux_kontext_unet_name": "flux1-kontext-dev-Q4_K_M.gguf",
    "flux_kontext_clip_l_name": "clip_l.safetensors",
    "flux_kontext_t5_name": "t5xxl_fp8_e4m3fn.safetensors",
    "flux_kontext_vae_name": "ae.safetensors",
    "flux_kontext_guidance": 2.5,
    "flux_kontext_steps": 20,
    "flux_kontext_sampler": "euler",
    "flux_kontext_scheduler": "simple",
    "flux_kontext_ref_per_character": 3,
    "flux_kontext_max_refs_per_scene": 4,
}

# ---------------------------------------------------------------------------
# Runtime settings dict – populated by load_settings()
# ---------------------------------------------------------------------------
_settings: Dict[str, Any] = {}


def _autodetect_comfyui(settings: Dict[str, Any]) -> None:
    """
    Fill in comfyui_root / comfyui_launcher when they're blank by probing
    the common install locations. Keeps the fork device-agnostic: no
    machine-specific path is baked into the shipped settings. A value the
    user has already set (GUI or user_settings.json) is never overwritten.
    """
    if settings.get("comfyui_root"):
        return
    home = Path.home()
    candidates = [
        Path(r"C:\ComfyUI\ComfyUI_windows_portable"),
        Path(r"C:\ComfyUI"),
        home / "ComfyUI" / "ComfyUI_windows_portable",
        home / "ComfyUI",
        home / "Documents" / "ComfyUI",
        Path(r"D:\ComfyUI\ComfyUI_windows_portable"),
        Path(r"D:\ComfyUI"),
    ]
    for root in candidates:
        if root.is_dir():
            settings["comfyui_root"] = str(root)
            # Prefer the NVIDIA launcher, fall back to any run_*.bat
            for launcher in ("run_nvidia_gpu.bat", "run_cpu.bat"):
                lp = root / launcher
                if lp.is_file() and not settings.get("comfyui_launcher"):
                    settings["comfyui_launcher"] = str(lp)
            log.info("Auto-detected ComfyUI at %s", root)
            return


def load_settings() -> Dict[str, Any]:
    """Load user_settings.json, merge with defaults, return dict."""
    global _settings
    _settings = dict(DEFAULTS)
    if SETTINGS_PATH.exists():
        try:
            with open(SETTINGS_PATH, "r", encoding="utf-8") as f:
                user = json.load(f)
            _settings.update(user)
            log.info("Loaded user settings from %s", SETTINGS_PATH)
        except Exception as exc:
            log.warning("Failed to load user settings: %s – using defaults", exc)
    else:
        log.info("No user_settings.json found – using defaults")

    # Secrets come from the environment when not set in the file, so no API
    # key is ever committed to this fork. OPENROUTER_API_KEY wins only when
    # the stored key is blank.
    if not _settings.get("openrouter_api_key"):
        env_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
        if env_key:
            _settings["openrouter_api_key"] = env_key
            log.info("Loaded OpenRouter API key from OPENROUTER_API_KEY env var")

    # Device-agnostic ComfyUI discovery when no path is configured.
    _autodetect_comfyui(_settings)
    return _settings


def save_settings(overrides: Dict[str, Any] | None = None) -> None:
    """Persist current settings (with optional overrides) to disk."""
    if overrides:
        _settings.update(overrides)
    with open(SETTINGS_PATH, "w", encoding="utf-8") as f:
        json.dump(_settings, f, indent=2)
    log.info("Saved settings to %s", SETTINGS_PATH)


def get(key: str, default: Any = None) -> Any:
    """Retrieve a single setting value."""
    if not _settings:
        load_settings()
    return _settings.get(key, default)


def set(key: str, value: Any) -> None:
    """Set a single setting value in memory (call save_settings() to persist)."""
    if not _settings:
        load_settings()
    _settings[key] = value


def settings() -> Dict[str, Any]:
    """Return the full settings dict (loads lazily)."""
    if not _settings:
        load_settings()
    return dict(_settings)


# ---------------------------------------------------------------------------
# Pipeline stage names (canonical ordering)
# ---------------------------------------------------------------------------
STAGES = [
    "project_init",
    "audio_analysis",
    "lyrics_analysis",
    "creative_direction",
    "character_setup",      # NEW: extract characters from treatment + generate reference images
    "timeline_planning",
    "scene_prompts",
    "image_ingest",
    "image_selection",
    "ia2v_handoff",
    "timeline_assembly",
    "render_export",
]

# ---------------------------------------------------------------------------
# Negative prompt (shared across image / video generation)
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# FFmpeg / ffprobe (search in ComfyUI root, then fall back to system PATH)
# ---------------------------------------------------------------------------
def _find_ffmpeg():
    """Locate ffmpeg.exe, preferring ComfyUI-bundled copy."""
    comfyui_root = get("comfyui_root", "")
    candidates = [
        os.path.join(comfyui_root, "ffmpeg.exe"),
        os.path.join(comfyui_root, "ffmpeg", "ffmpeg.exe"),
    ]
    for c in candidates:
        if os.path.isfile(c):
            return c
    return "ffmpeg"  # fall back to PATH


def _find_ffprobe():
    """Locate ffprobe.exe, preferring ComfyUI-bundled copy."""
    comfyui_root = get("comfyui_root", "")
    candidates = [
        os.path.join(comfyui_root, "ffprobe.exe"),
        os.path.join(comfyui_root, "ffmpeg", "ffprobe.exe"),
    ]
    for c in candidates:
        if os.path.isfile(c):
            return c
    return "ffprobe"  # fall back to PATH


FFMPEG_PATH = _find_ffmpeg()
FFPROBE_PATH = _find_ffprobe()

# ---------------------------------------------------------------------------
# Negative prompt (shared across image / video generation)
# ---------------------------------------------------------------------------
NEGATIVE_PROMPT = (
    "blurry, deformed, low quality, watermark, text overlay, "
    "cropped, out of frame, duplicate, ugly, disfigured"
)
