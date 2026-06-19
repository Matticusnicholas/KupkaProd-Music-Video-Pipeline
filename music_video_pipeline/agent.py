"""
Agent – main orchestrator for the Music Video Pipeline.

Coordinates all pipeline stages, handles CLI arguments, manages logging,
and runs preflight checks.  Mirrors the KupkaProd agent pattern.

Usage:
    python -m music_video_pipeline --song path/to/song.wav --project my_video
    python -m music_video_pipeline --resume my_video
    python -m music_video_pipeline --gui
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

from . import config
from . import project_manager as pm
from . import resume_manager as rm
from . import audio_analyzer
from . import lyrics_parser
from . import creative_director
from . import character_manager
from . import timeline_planner
from . import scene_prompt_gen
from . import image_ingest
from . import ia2v_handoff
from . import timeline_assembler
from . import render_exporter
from . import llm_backend as llm
from .comfyui_client import ComfyUIClient

log = logging.getLogger("music_video_pipeline")


# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------

def setup_logging(project_name: str | None = None, level: str = "INFO"):
    """Configure dual console + file logging."""
    root = logging.getLogger("music_video_pipeline")
    root.setLevel(getattr(logging, level.upper(), logging.INFO))

    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")

    # Console
    ch = logging.StreamHandler()
    ch.setFormatter(fmt)
    root.addHandler(ch)

    # File (per project)
    if project_name:
        log_dir = config.DEFAULT_OUTPUT_DIR / project_name
        log_dir.mkdir(parents=True, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        fh = logging.FileHandler(log_dir / f"logs_{ts}.txt", encoding="utf-8")
        fh.setFormatter(fmt)
        root.addHandler(fh)


# ---------------------------------------------------------------------------
# Preflight checks
# ---------------------------------------------------------------------------

def preflight(need_comfyui: bool = False) -> bool:
    """Run preflight checks. Returns True if all pass."""
    ok = True

    # Check FFmpeg
    try:
        import subprocess
        result = subprocess.run([config.FFMPEG_PATH, "-version"], capture_output=True, timeout=10)
        if result.returncode != 0:
            log.warning("FFmpeg check returned non-zero")
    except Exception:
        log.error("FFmpeg not found – required for assembly/export")
        ok = False

    # Check librosa
    try:
        import librosa
    except ImportError:
        log.error("librosa not installed – required for audio analysis (pip install librosa)")
        ok = False

    # Check / start Ollama
    if llm.ensure_ollama_running():
        models = llm.list_ollama_models()
        log.info("Ollama OK – %d models available", len(models))
        creative = config.get("ollama_model_creative")
        if creative and not any(creative in m for m in models):
            log.warning("Creative model '%s' not found in Ollama", creative)
    else:
        log.error("Ollama not reachable at %s – could not auto-start",
                  config.get("ollama_host"))
        ok = False

    # Check ComfyUI (optional) – auto-launch if not running
    if need_comfyui:
        client = ComfyUIClient()
        if client.is_alive():
            log.info("ComfyUI OK at %s", client.host)
        else:
            launcher = config.get("comfyui_launcher", "")
            if launcher and os.path.isfile(launcher):
                log.info("ComfyUI not running – launching: %s", launcher)
                import subprocess as _sp
                _sp.Popen(
                    launcher,
                    cwd=os.path.dirname(launcher),
                    creationflags=_sp.CREATE_NEW_PROCESS_GROUP,
                )
                # Poll until the API responds
                timeout = config.get("comfyui_startup_timeout", 120)
                deadline = time.time() + timeout
                while time.time() < deadline:
                    if client.is_alive():
                        log.info("ComfyUI is ready at %s", client.host)
                        break
                    time.sleep(3)
                else:
                    log.error("ComfyUI did not start within %ds", timeout)
                    ok = False
            else:
                log.warning("ComfyUI not reachable at %s – no launcher configured",
                           client.host)

    return ok


# ---------------------------------------------------------------------------
# Pipeline execution
# ---------------------------------------------------------------------------

def run(
    project_name: str,
    song_path: str | None = None,
    lyrics_path: str | None = None,
    user_prompt: str | None = None,
    style_guidance: str | None = None,
    resume: bool = False,
    lazy: bool = False,
    stages_only: list | None = None,
    use_comfyui: bool = False,
) -> Dict[str, Any]:
    """
    Run the full pipeline (or resume from last checkpoint).

    Parameters
    ----------
    project_name : str
        Project name.
    song_path : str, optional
        Path to song file (required for new projects).
    lyrics_path : str, optional
        Path to lyrics file.
    user_prompt : str, optional
        Creative brief.
    style_guidance : str, optional
        Short style steer.
    resume : bool
        If True, resume existing project.
    lazy : bool
        If True, auto-select best images and skip interactive review.
    stages_only : list, optional
        Run only specific stages.
    use_comfyui : bool
        Whether to use ComfyUI for generation.

    Returns
    -------
    dict – final project state
    """
    config.load_settings()
    setup_logging(project_name, config.get("log_level", "INFO"))

    log.info("=" * 60)
    log.info("KupkaProd Music Video Pipeline")
    log.info("=" * 60)

    # Load or create project
    if resume:
        log.info("Resuming project: %s", project_name)
        state = pm.load_project(project_name)
    else:
        if not song_path:
            raise ValueError("--song is required for new projects")
        state = pm.create_project(
            name=project_name,
            song_path=song_path,
            lyrics_path=lyrics_path,
            user_prompt=user_prompt,
            style_guidance=style_guidance,
        )

    # Print status
    log.info("\n%s", rm.print_status(state))

    # Preflight
    preflight(need_comfyui=use_comfyui)

    # Determine stages to run
    if stages_only:
        to_run = [s for s in stages_only if s in config.STAGES]
    else:
        to_run = rm.stages_to_run(state)

    if not to_run:
        log.info("All stages complete – nothing to do")
        return state

    # ComfyUI client (lazy init)
    client = None
    if use_comfyui:
        client = ComfyUIClient()

    # ---- Execute stages ----
    for stage in to_run:
        if rm.can_skip(state, stage) and stage not in (stages_only or []):
            log.info("Skipping completed stage: %s", stage)
            continue

        log.info("")
        log.info("=" * 60)
        log.info("STAGE: %s", stage)
        log.info("=" * 60)

        try:
            _run_stage(state, stage, client, lazy)
            pm.mark_stage_complete(state, stage)
        except Exception as exc:
            log.error("Stage '%s' failed: %s", stage, exc, exc_info=True)
            pm.save_state(state)
            raise

    log.info("")
    log.info("=" * 60)
    log.info("Pipeline complete!")
    log.info("=" * 60)
    log.info("\n%s", rm.print_status(state))

    return state


def _run_stage(
    state: Dict[str, Any],
    stage: str,
    client: Optional[ComfyUIClient],
    lazy: bool,
) -> None:
    """Execute a single pipeline stage."""

    if stage == "project_init":
        # Already done by create_project / load_project
        log.info("Project initialised: %s (mode=%s)", state["project_name"], state.get("mode"))

    elif stage == "audio_analysis":
        audio_analysis = audio_analyzer.analyze(state)
        log.info("Audio: %.1fs, %.1f BPM, %d sections",
                 audio_analysis["duration_seconds"],
                 audio_analysis["bpm"],
                 len(audio_analysis.get("sections", [])))

    elif stage == "lyrics_analysis":
        result = lyrics_parser.analyze(state)
        if result:
            log.info("Lyrics: %d lines, %d motifs",
                     result.get("total_lines", 0),
                     len(result.get("recurring_motifs", [])))
        else:
            log.info("No lyrics to analyze – proceeding in instrumental mode")

    elif stage == "creative_direction":
        audio_data = _load_analysis(state, "audio_features.json")
        lyrics_data = _load_analysis(state, "lyrics_analysis.json")
        treatment = creative_director.generate_treatment(state, audio_data, lyrics_data)
        log.info("Treatment: %s (%s)",
                 treatment.get("treatment_name"),
                 treatment.get("treatment_type"))

    elif stage == "character_setup":
        # Extract the cast from the treatment's subject_suggestions and
        # generate per-character reference portraits. Only meaningful when
        # use_flux2_keyframes is enabled — for projects that don't use
        # Flux 2 refs, this stage is a no-op that just logs and moves on
        # (still gets marked complete so resume logic flows through).
        if not bool(config.get("use_flux2_keyframes", False)):
            log.info("character_setup: use_flux2_keyframes is OFF — "
                     "skipping character extraction (no-op)")
        else:
            treatment = _load_analysis(state, "creative_treatment.json")
            if not treatment:
                raise RuntimeError(
                    "character_setup: creative_treatment.json is missing. "
                    "Re-run creative_direction first."
                )
            chars = character_manager.extract_characters(treatment)
            if not chars:
                # Not strictly an error — the treatment might be pure
                # abstract/landscape. We still save an empty manifest so
                # image_ingest can skip the flux2 path cleanly.
                log.warning("character_setup: no characters extracted from "
                            "treatment (subject_suggestions empty or absent). "
                            "Saving empty manifest.")
                character_manager.save_manifest(state, [])
            else:
                chars = character_manager.generate_character_references(
                    state, chars, client,
                )
                character_manager.save_manifest(state, chars)
                total_refs = sum(len(c.get("reference_paths", [])) for c in chars)
                log.info("character_setup: %d character(s), %d reference image(s) saved",
                         len(chars), total_refs)
                if total_refs == 0:
                    raise RuntimeError(
                        "character_setup: 0 reference images were produced. "
                        "Check the log above for per-character failures "
                        "(bad prompt, image backend error, safety filter, etc)."
                    )

    elif stage == "timeline_planning":
        audio_data = _load_analysis(state, "audio_features.json")
        treatment = _load_analysis(state, "creative_treatment.json")
        scenes = timeline_planner.plan_timeline(state, audio_data, treatment,
                                                 _load_analysis(state, "lyrics_analysis.json"))
        log.info("Timeline: %d scenes planned", len(scenes))

    elif stage == "scene_prompts":
        treatment = _load_analysis(state, "creative_treatment.json")
        scenes = scene_prompt_gen.generate_prompts(state, treatment)
        log.info("Prompts generated for %d scenes", len(scenes))

    elif stage == "image_ingest":
        # OpenRouter image API works without ComfyUI
        if client or llm.is_openrouter_image_active():
            results = image_ingest.generate_keyframes(state, client)
            log.info("Generated keyframes for %d scenes", len(results))
        else:
            log.info("No ComfyUI and no OpenRouter image API – skipping keyframe generation "
                     "(import images manually, run with --comfyui, or enable OpenRouter image)")

    elif stage == "image_selection":
        treatment = _load_analysis(state, "creative_treatment.json")
        # Check if any scenes have candidates
        has_candidates = any(
            s.get("keyframe_candidates") for s in state.get("scenes", [])
        )
        if has_candidates:
            selections = image_ingest.rank_and_select(state, treatment)
            log.info("Selected images for %d scenes", len(selections))
        else:
            log.info("No image candidates to rank – "
                     "run image_ingest first or import images manually")

    elif stage == "ia2v_handoff":
        manifests = ia2v_handoff.build_handoff(state)
        log.info("ia2v handoff built: %d manifests", len(manifests))

        # Execute ia2v if backend available
        if client:
            backend = ia2v_handoff.LTX23Backend(client)
            results = ia2v_handoff.execute_ia2v(state, backend)
            successful = sum(1 for v in results.values() if v)
            log.info("ia2v: %d/%d clips generated", successful, len(results))
            if successful == 0:
                # Don't silently mark this stage complete with zero clips —
                # downstream assembly/export will have nothing to work with.
                raise RuntimeError(
                    f"ia2v_handoff produced 0/{len(results)} video clips. "
                    "Check ComfyUI logs."
                )
        else:
            # No ComfyUI client → manifests built but no videos exist. Refuse
            # to mark this stage complete, otherwise the user can never tell
            # they need to re-run with ComfyUI enabled.
            raise RuntimeError(
                "ia2v_handoff: no ComfyUI client. Manifests were built but no "
                "videos were generated. Enable the 'Use ComfyUI' checkbox and "
                "re-run, or use an external ia2v tool and import clips manually."
            )

    elif stage == "timeline_assembly":
        crossfade = config.get("crossfade_duration", 0) > 0
        result = timeline_assembler.assemble(state, crossfade=crossfade)
        if result:
            log.info("Assembly complete: %s", result)
        else:
            # Don't mark complete on empty output — render_export would fail next
            # and the user would be stuck with both stages "complete" but no video.
            raise RuntimeError(
                "timeline_assembly produced no output. Check that scene clips "
                "exist on disk (run ia2v_handoff first with ComfyUI enabled)."
            )

    elif stage == "render_export":
        final = render_exporter.export_final(state, quality="high")
        if final:
            log.info("Final video: %s (%.1f MB)",
                     final, final.stat().st_size / (1024 * 1024))
            # Optional evaluation
            eval_result = render_exporter.evaluate_final(state)
            if eval_result:
                log.info("Quality score: %s/10", eval_result.get("overall"))
        else:
            raise RuntimeError(
                "render_export failed – no draft video to export. "
                "Run timeline_assembly first."
            )

    else:
        log.warning("Unknown stage: %s", stage)


def _load_analysis(state: Dict[str, Any], filename: str) -> Optional[Dict[str, Any]]:
    """Load an analysis JSON file, return None if not found."""
    path = pm.resolve_path(state, f"analysis/{filename}")
    if path.exists():
        import json
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return None


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="music_video_pipeline",
        description="KupkaProd Music Video Pipeline – AI-assisted music video production",
    )
    parser.add_argument("--project", "-p", help="Project name")
    parser.add_argument("--song", "-s", help="Path to song file (WAV, MP3, FLAC)")
    parser.add_argument("--lyrics", "-l", help="Path to lyrics text file")
    parser.add_argument("--prompt", help="Creative brief / directions")
    parser.add_argument("--style", help="Style guidance (e.g. 'dark futuristic')")
    parser.add_argument("--resume", "-r", action="store_true", help="Resume existing project")
    parser.add_argument("--lazy", action="store_true", help="Auto-select best images, skip review")
    parser.add_argument("--comfyui", action="store_true", help="Use ComfyUI for generation")
    parser.add_argument("--stage", action="append", help="Run only specific stage(s)")
    parser.add_argument("--status", action="store_true", help="Show project status and exit")
    parser.add_argument("--list", action="store_true", help="List all projects")
    parser.add_argument("--gui", action="store_true", help="Launch GUI")
    parser.add_argument("--reset-from", help="Reset pipeline from this stage onwards")
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    config.load_settings()

    if args.list:
        projects = pm.list_projects()
        if projects:
            print("Projects:")
            for p in projects:
                print(f"  {p}")
        else:
            print("No projects found")
        return

    if args.gui:
        from . import gui
        gui.launch()
        return

    if not args.project:
        parser.error("the following arguments are required: --project/-p")

    if args.status:
        state = pm.load_project(args.project)
        print(rm.print_status(state))
        return

    if args.reset_from:
        state = pm.load_project(args.project)
        rm.reset_from(state, args.reset_from)
        print(rm.print_status(state))
        return

    state = run(
        project_name=args.project,
        song_path=args.song,
        lyrics_path=args.lyrics,
        user_prompt=args.prompt,
        style_guidance=args.style,
        resume=args.resume,
        lazy=args.lazy,
        stages_only=args.stage,
        use_comfyui=args.comfyui,
    )


if __name__ == "__main__":
    main()
