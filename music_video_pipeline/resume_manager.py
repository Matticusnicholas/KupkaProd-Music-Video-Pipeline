"""
Resume Manager – determines which pipeline stages need to run and which
can be skipped based on project state.

Follows the KupkaProd pattern of checkpoint-based resume: each stage
writes its outputs to disk and marks itself complete in project_state.json.
On resume, completed stages are skipped.
"""

from __future__ import annotations

import logging
from typing import Dict, Any, List, Tuple

from . import config
from . import project_manager as pm

log = logging.getLogger(__name__)


# Per-stage in-state progress markers that should be wiped on reset.
# These are JUST the pointers in project_state.json — the actual asset files
# on disk (images, videos, JSON analysis files, scene prompts) are left alone.
#
# scene_keys → cleared from every entry in state["scenes"]
# top_keys   → cleared from the top-level state dict
# scene_status_reset → if scene["status"] is one of these, reset it to "planned"
_STAGE_RESET_KEYS: Dict[str, Dict[str, Any]] = {
    "character_setup": {
        # Wipe the in-state character list so the next run re-extracts from
        # the treatment. Reference image FILES on disk under project/characters/
        # are intentionally left alone — character_manager's generator skips
        # any ref_NN.png that already exists, so re-running character_setup
        # after a wipe reuses the existing refs instead of regenerating them.
        "top_keys": ["characters"],
    },
    "image_ingest": {
        "scene_keys": ["keyframe_candidates"],
    },
    "image_selection": {
        "scene_keys": ["selected_image"],
    },
    "ia2v_handoff": {
        "scene_keys": ["clip_path", "actual_duration"],
        "scene_status_reset": ["clip_generated", "clip_failed"],
    },
    "timeline_assembly": {
        "top_keys": ["draft_video_path"],
    },
    "render_export": {
        "top_keys": ["final_video_path"],
    },
}


def _clear_stage_progress_markers(state: Dict[str, Any], stages: List[str]) -> int:
    """
    Wipe in-state progress markers for the given stages.

    Returns the number of fields cleared (for logging). Does NOT touch any
    asset files on disk.
    """
    cleared = 0
    scenes = state.get("scenes", []) or []
    for stage in stages:
        spec = _STAGE_RESET_KEYS.get(stage)
        if not spec:
            continue
        for key in spec.get("top_keys", []):
            if state.get(key) is not None:
                state[key] = None
                cleared += 1
        scene_keys = spec.get("scene_keys", [])
        status_reset = spec.get("scene_status_reset", [])
        for scene in scenes:
            for key in scene_keys:
                if key in scene and scene.get(key) is not None:
                    scene[key] = None
                    cleared += 1
            if status_reset and scene.get("status") in status_reset:
                scene["status"] = "planned"
                cleared += 1
    return cleared


def stages_to_run(state: Dict[str, Any]) -> List[str]:
    """
    Return the ordered list of stages that still need to execute.

    Skips any stage already in ``state["stages_completed"]``.
    """
    completed = set(state.get("stages_completed", []))
    remaining = [s for s in config.STAGES if s not in completed]
    if remaining:
        log.info(
            "Resume: %d/%d stages remaining → %s",
            len(remaining),
            len(config.STAGES),
            ", ".join(remaining),
        )
    else:
        log.info("All stages complete – nothing to run")
    return remaining


def next_stage(state: Dict[str, Any]) -> str | None:
    """Return the next stage to execute, or None if all complete."""
    remaining = stages_to_run(state)
    return remaining[0] if remaining else None


def can_skip(state: Dict[str, Any], stage: str) -> bool:
    """Check whether a stage can be safely skipped."""
    return pm.is_stage_complete(state, stage)


def reset_stage(state: Dict[str, Any], stage: str) -> None:
    """
    Remove a stage from the completed list so it will re-run.

    Also resets any downstream stages that depend on it AND wipes their
    in-state progress markers (clip_path, selected_image, draft_video_path,
    etc.) so the pipeline can't auto-skip them on the next run because of
    stale references. Asset files on disk are NOT touched — this only
    clears pointers in project_state.json.
    """
    idx = config.STAGES.index(stage) if stage in config.STAGES else -1
    if idx < 0:
        log.warning("Unknown stage '%s' – cannot reset", stage)
        return

    # Reset this stage and everything after it
    to_reset = config.STAGES[idx:]
    completed = state.get("stages_completed", [])
    state["stages_completed"] = [s for s in completed if s not in to_reset]

    # Wipe in-state progress markers for the reset stages so old projects
    # with stale clip_path / draft_video_path / etc. don't auto-complete.
    cleared = _clear_stage_progress_markers(state, to_reset)

    pm.save_state(state)
    log.info("Reset stages: %s", ", ".join(to_reset))
    if cleared:
        log.info("Cleared %d in-state progress marker(s) (asset files left intact)",
                 cleared)


def reset_from(state: Dict[str, Any], stage: str) -> None:
    """Reset a stage and all downstream stages."""
    reset_stage(state, stage)


def stage_status(state: Dict[str, Any]) -> List[Tuple[str, str]]:
    """
    Return a list of ``(stage_name, status)`` tuples.

    Status is one of: ``"completed"``, ``"pending"``, ``"next"``.
    """
    completed = set(state.get("stages_completed", []))
    result = []
    found_next = False
    for s in config.STAGES:
        if s in completed:
            result.append((s, "completed"))
        elif not found_next:
            result.append((s, "next"))
            found_next = True
        else:
            result.append((s, "pending"))
    return result


def print_status(state: Dict[str, Any]) -> str:
    """Return a human-readable status summary."""
    lines = [f"Project: {state['project_name']}  Mode: {state.get('mode', '?')}"]
    lines.append("-" * 50)
    for stage, status in stage_status(state):
        marker = {"completed": "[x]", "next": "[>]", "pending": "[ ]"}[status]
        lines.append(f"  {marker} {stage}")
    lines.append("-" * 50)
    total = len(config.STAGES)
    done = len(state.get("stages_completed", []))
    lines.append(f"  {done}/{total} stages complete")
    return "\n".join(lines)
