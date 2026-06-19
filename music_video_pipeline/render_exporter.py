"""
Render Exporter – final export, quality checks, and render manifest.

Produces the final video with proper encoding and generates export
manifests documenting the full pipeline run.
"""

from __future__ import annotations

import json
import logging
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from . import config
from . import project_manager as pm
from . import llm_backend as llm

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def export_final(
    state: Dict[str, Any],
    quality: str = "high",
) -> Optional[Path]:
    """
    Export the final video with production-quality encoding.

    Parameters
    ----------
    quality : str
        "draft", "medium", or "high" – controls encoding preset and bitrate.

    Returns
    -------
    Path to the final video, or None on failure.
    """
    draft_rel = state.get("draft_video_path")
    if not draft_rel:
        log.error("No draft video to export – run assembly first")
        return None

    draft = pm.resolve_path(state, draft_rel)
    if not draft.exists():
        log.error("Draft video missing: %s", draft)
        return None

    project_dir = pm.project_root(state)
    output_dir = project_dir / "output"
    final_path = output_dir / "final_video.mp4"

    presets = {
        "draft": {"preset": "ultrafast", "crf": "28", "audio_bitrate": "128k"},
        "medium": {"preset": "medium", "crf": "23", "audio_bitrate": "192k"},
        "high": {"preset": "slow", "crf": "18", "audio_bitrate": "320k"},
    }
    p = presets.get(quality, presets["high"])

    log.info("Exporting final video (quality=%s)", quality)

    cmd = [
        config.FFMPEG_PATH, "-y", "-hide_banner", "-loglevel", "warning",
        "-i", str(draft),
        "-c:v", config.get("output_video_codec", "libx264"),
        "-preset", p["preset"],
        "-crf", p["crf"],
        "-pix_fmt", "yuv420p",
        "-c:a", config.get("output_audio_codec", "aac"),
        "-b:a", p["audio_bitrate"],
        "-movflags", "+faststart",
        str(final_path),
    ]

    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        if result.returncode != 0:
            log.error("Final export failed: %s", result.stderr[:500])
            # Fallback: just copy draft
            shutil.copy2(draft, final_path)
            log.info("Fell back to draft copy")
    except subprocess.TimeoutExpired:
        log.error("Export timed out")
        return None

    if final_path.exists():
        state["final_video_path"] = f"output/{final_path.name}"
        state["completed_at"] = datetime.now(timezone.utc).isoformat()
        pm.save_state(state)

        # Generate export manifest
        _write_export_manifest(state, final_path, quality)

        size_mb = final_path.stat().st_size / (1024 * 1024)
        log.info("Final video exported: %s (%.1f MB)", final_path, size_mb)
        return final_path

    return None


def evaluate_final(state: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """
    Run a quality evaluation on the final video using vision LLM.

    Extracts sample frames and evaluates pacing, continuity, and overall quality.
    """
    final_rel = state.get("final_video_path") or state.get("draft_video_path")
    if not final_rel:
        log.warning("No video to evaluate")
        return None

    final_path = pm.resolve_path(state, final_rel)
    if not final_path.exists():
        return None

    log.info("Evaluating final video: %s", final_path)

    # Extract frames
    frames = _extract_sample_frames(final_path, max_frames=20)
    if not frames:
        log.warning("Could not extract frames for evaluation")
        return None

    scenes_summary = []
    for scene in state.get("scenes", []):
        scenes_summary.append(
            f"Scene {scene.get('scene_id')}: {scene.get('section')} "
            f"({scene.get('start', 0):.1f}s-{scene.get('end', 0):.1f}s) – "
            f"{scene.get('purpose', '')}"
        )

    eval_prompt = (
        f"Evaluate this assembled music video.\n\n"
        f"Timeline ({len(state.get('scenes', []))} scenes):\n"
        + "\n".join(scenes_summary[:20])
        + "\n\nRate these aspects 1-10 and explain:\n"
        f"1. Visual pacing: Do cuts and transitions feel musical?\n"
        f"2. Visual continuity: Do scenes flow together?\n"
        f"3. Style consistency: Is the visual style coherent?\n"
        f"4. Energy matching: Do visuals match the apparent energy?\n"
        f"5. Overall quality: Professional impression?\n\n"
        f"Return JSON: {{pacing: N, continuity: N, style: N, energy_match: N, "
        f"overall: N, problem_scenes: [...], notes: '...'}}"
    )

    try:
        response = llm.chat_vision(
            eval_prompt,
            image_paths=frames[:10],  # Vision models have image limits
            temperature=0.3,
            max_tokens=2048,
        )
        evaluation = llm.parse_json_from_llm(response)
        if isinstance(evaluation, dict):
            # Save evaluation
            eval_path = pm.resolve_path(state, "analysis/final_evaluation.json")
            with open(eval_path, "w", encoding="utf-8") as f:
                json.dump(evaluation, f, indent=2)
            log.info("Final evaluation: overall=%s/10", evaluation.get("overall"))
            return evaluation
    except Exception as exc:
        log.warning("Final evaluation failed: %s", exc)

    return None


# ---------------------------------------------------------------------------
# Internal
# ---------------------------------------------------------------------------

def _extract_sample_frames(
    video_path: Path, max_frames: int = 20, fps: float = 0.5,
) -> List[Path]:
    """Extract sample frames from a video using FFmpeg."""
    import tempfile
    tmpdir = Path(tempfile.mkdtemp(prefix="mvp_frames_"))

    cmd = [
        config.FFMPEG_PATH, "-y", "-hide_banner", "-loglevel", "warning",
        "-i", str(video_path),
        "-vf", f"fps={fps}",
        "-frames:v", str(max_frames),
        "-q:v", "2",
        str(tmpdir / "frame_%04d.jpg"),
    ]

    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        if result.returncode != 0:
            log.warning("Frame extraction failed: %s", result.stderr[:300])
            return []
    except Exception as exc:
        log.warning("Frame extraction error: %s", exc)
        return []

    frames = sorted(tmpdir.glob("frame_*.jpg"))
    return frames[:max_frames]


def _write_export_manifest(
    state: Dict[str, Any],
    final_path: Path,
    quality: str,
) -> None:
    """Write a comprehensive export manifest."""
    scenes = state.get("scenes", [])
    total_dur = sum(s.get("target_duration", s.get("duration", 0)) for s in scenes)

    manifest = {
        "export_time": datetime.now(timezone.utc).isoformat(),
        "project_name": state.get("project_name"),
        "mode": state.get("mode"),
        "quality_preset": quality,

        "video": {
            "path": str(final_path),
            "size_bytes": final_path.stat().st_size if final_path.exists() else 0,
            "codec": config.get("output_video_codec", "libx264"),
            "container": config.get("output_container", "mp4"),
        },

        "audio": {
            "master_track": state.get("master_audio_path"),
            "codec": config.get("output_audio_codec", "aac"),
            "handling": "clip_audio_stripped_master_only",
        },

        "timeline": {
            "total_scenes": len(scenes),
            "total_duration": round(total_dur, 2),
            "scenes": [
                {
                    "scene_id": s.get("scene_id"),
                    "start": s.get("start"),
                    "duration": s.get("target_duration", s.get("duration")),
                    "section": s.get("section"),
                    "status": s.get("status"),
                }
                for s in scenes
            ],
        },

        "pipeline": {
            "stages_completed": state.get("stages_completed", []),
            "created_at": state.get("created_at"),
            "completed_at": state.get("completed_at"),
        },
    }

    manifest_path = pm.resolve_path(state, "output/export_manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    log.info("Export manifest saved: %s", manifest_path)
