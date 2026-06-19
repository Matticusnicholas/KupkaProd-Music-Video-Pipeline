"""
Project Manager – creates, loads, and saves project state.

Each project lives in its own directory under the output root with a
standardised folder layout.  All important state is in JSON files that
can be inspected and edited by hand.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from . import config

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Project folder layout
# ---------------------------------------------------------------------------
_SUBDIRS = [
    "input",
    "input/optional_reference_images",
    "analysis",
    "scenes",
    "assembly",
    "output",
]


def _project_root(name: str) -> Path:
    base = Path(config.get("output_dir", config.DEFAULT_OUTPUT_DIR))
    return base / name


# ---------------------------------------------------------------------------
# State template
# ---------------------------------------------------------------------------

def _blank_state(project_name: str) -> Dict[str, Any]:
    return {
        "project_name": project_name,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "updated_at": datetime.now(timezone.utc).isoformat(),

        # Pipeline mode: "blank" | "guided" | "directed"
        "mode": "blank",
        "user_prompt": None,
        "style_guidance": None,

        # Input paths (relative to project root)
        "song_path": None,
        "lyrics_path": None,
        "master_audio_path": None,

        # Stage completion flags
        "stages_completed": [],

        # Analysis
        "audio_analysis_path": "analysis/audio_features.json",
        "lyrics_analysis_path": "analysis/lyrics_analysis.json",
        "creative_treatment_path": "analysis/creative_treatment.json",
        "timeline_plan_path": "analysis/timeline_plan.json",

        # Scenes (populated by timeline planner)
        "total_scenes": 0,
        "scenes": [],

        # Assembly
        "assembly_manifest_path": "assembly/assembly_manifest.json",
        "clip_timeline_path": "assembly/clip_timeline.json",

        # Output
        "draft_video_path": None,
        "final_video_path": None,

        # Metadata
        "song_duration_seconds": None,
        "bpm": None,
        "detected_sections": [],
    }


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def create_project(
    name: str,
    song_path: str | Path,
    lyrics_path: str | Path | None = None,
    user_prompt: str | None = None,
    style_guidance: str | None = None,
    force: bool = False,
) -> Dict[str, Any]:
    """
    Create a new project directory and initialise state.

    Parameters
    ----------
    name : str
        Project name (used as folder name).
    song_path : path
        Path to the input song file (WAV, MP3, FLAC, …).
    lyrics_path : path, optional
        Path to a lyrics text file.
    user_prompt : str, optional
        Creative brief / directions from the user.
    style_guidance : str, optional
        Short style steer (e.g. "dark futuristic", "VHS nostalgia").
    force : bool
        If True, overwrite existing project.

    Returns
    -------
    dict – project state
    """
    root = _project_root(name)
    state_file = root / "project_state.json"

    if root.exists() and state_file.exists() and not force:
        log.info("Project '%s' already exists – loading existing state", name)
        return load_project(name)

    log.info("Creating project '%s' at %s", name, root)
    root.mkdir(parents=True, exist_ok=True)
    for sub in _SUBDIRS:
        (root / sub).mkdir(parents=True, exist_ok=True)

    # Copy song into project
    song_src = Path(song_path)
    song_dest = root / "input" / song_src.name
    if song_src != song_dest:
        shutil.copy2(song_src, song_dest)
    log.info("Copied song → %s", song_dest)

    # Copy lyrics if provided
    lyrics_rel = None
    if lyrics_path:
        lp = Path(lyrics_path)
        lyrics_dest = root / "input" / lp.name
        if lp != lyrics_dest:
            shutil.copy2(lp, lyrics_dest)
        lyrics_rel = f"input/{lp.name}"
        log.info("Copied lyrics → %s", lyrics_dest)

    # Determine mode
    if user_prompt and style_guidance:
        mode = "directed"
    elif user_prompt:
        mode = "directed"
    elif style_guidance:
        mode = "guided"
    else:
        mode = "blank"

    # Build state
    state = _blank_state(name)
    state["song_path"] = f"input/{song_src.name}"
    state["master_audio_path"] = f"input/{song_src.name}"
    state["lyrics_path"] = lyrics_rel
    state["user_prompt"] = user_prompt
    state["style_guidance"] = style_guidance
    state["mode"] = mode

    # Save user prompt file if provided
    if user_prompt:
        prompt_path = root / "input" / "user_prompt.txt"
        prompt_path.write_text(user_prompt, encoding="utf-8")

    save_state(state)

    # Write project config
    proj_config = {
        "project_name": name,
        "created_at": state["created_at"],
        "mode": mode,
        "pipeline_version": "0.1.0",
    }
    with open(root / "project_config.json", "w", encoding="utf-8") as f:
        json.dump(proj_config, f, indent=2)

    log.info("Project '%s' initialised (mode=%s)", name, mode)
    return state


def load_project(name: str) -> Dict[str, Any]:
    """Load project state from disk."""
    root = _project_root(name)
    state_file = root / "project_state.json"
    if not state_file.exists():
        raise FileNotFoundError(f"No project state found at {state_file}")
    with open(state_file, "r", encoding="utf-8") as f:
        state = json.load(f)
    log.info("Loaded project '%s' (%d stages completed)", name, len(state.get("stages_completed", [])))
    return state


def save_state(state: Dict[str, Any]) -> None:
    """Persist project state to disk."""
    name = state["project_name"]
    root = _project_root(name)
    root.mkdir(parents=True, exist_ok=True)
    state["updated_at"] = datetime.now(timezone.utc).isoformat()
    state_file = root / "project_state.json"
    with open(state_file, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2, default=str)
    log.debug("State saved → %s", state_file)


def project_root(state: Dict[str, Any]) -> Path:
    """Return the absolute project root directory."""
    return _project_root(state["project_name"])


def resolve_path(state: Dict[str, Any], rel: str) -> Path:
    """Resolve a project-relative path to absolute."""
    return _project_root(state["project_name"]) / rel


def scene_dir(state: Dict[str, Any], scene_id: str) -> Path:
    """Return (and create) the directory for a specific scene."""
    d = _project_root(state["project_name"]) / "scenes" / scene_id
    d.mkdir(parents=True, exist_ok=True)
    return d


def save_analysis(state: Dict[str, Any], filename: str, data: Any) -> Path:
    """Save a JSON analysis file and return its path."""
    root = _project_root(state["project_name"])
    path = root / "analysis" / filename
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, default=str)
    log.info("Saved analysis → %s", path)
    return path


def mark_stage_complete(state: Dict[str, Any], stage: str) -> None:
    """Mark a pipeline stage as completed in state."""
    if stage not in state.get("stages_completed", []):
        state.setdefault("stages_completed", []).append(stage)
    save_state(state)
    log.info("Stage '%s' marked complete", stage)


def is_stage_complete(state: Dict[str, Any], stage: str) -> bool:
    """Check whether a pipeline stage has been completed."""
    return stage in state.get("stages_completed", [])


def list_projects() -> List[str]:
    """List all project names in the output directory."""
    base = Path(config.get("output_dir", config.DEFAULT_OUTPUT_DIR))
    if not base.exists():
        return []
    return [
        d.name for d in sorted(base.iterdir())
        if d.is_dir() and (d / "project_state.json").exists()
    ]


def ensure_scene_dirs(state: Dict[str, Any]) -> None:
    """Create scene subdirectories for all scenes in the timeline."""
    for scene in state.get("scenes", []):
        sid = scene.get("scene_id", f"scene_{scene.get('scene_number', 0):03d}")
        d = scene_dir(state, sid)
        for sub in ["candidate_images", "selected_images", "ia2v_ready"]:
            (d / sub).mkdir(parents=True, exist_ok=True)
