"""
ia2v Handoff Builder – prepares everything needed for downstream
image-to-video generation.

This module is designed as an adapter layer: it packages scene data into
a standardised handoff manifest that any ia2v backend can consume.
The actual ia2v execution is handled by backend adapters (currently
LTX 2.3 via ComfyUI).

Output: per-scene ia2v_ready/ directory + handoff manifest
"""

from __future__ import annotations

import json
import logging
import math
import random
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Protocol

from . import config
from . import project_manager as pm
from .comfyui_client import ComfyUIClient

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# ffmpeg helpers for clip-chain extension modes
# ---------------------------------------------------------------------------

def _extract_last_frame(video_path: Path, output_png: Path) -> Path | None:
    """
    Extract the final frame of a video clip as a PNG.

    Used by extend_scene_mode and continuous_video_mode to feed the end of
    one clip back as the starting image of the next clip.

    Returns the PNG path on success, None on failure.
    """
    if not video_path.exists() or video_path.stat().st_size < 100:
        log.error("_extract_last_frame: source missing or empty: %s", video_path)
        return None
    output_png.parent.mkdir(parents=True, exist_ok=True)

    # -sseof -0.1 seeks to ~100ms before EOF, then -frames:v 1 grabs the
    # first frame from that point. Robust against fractional last-frame
    # issues on some codecs.
    cmd = [
        config.FFMPEG_PATH,
        "-y", "-hide_banner", "-loglevel", "error",
        "-sseof", "-0.1",
        "-i", str(video_path),
        "-frames:v", "1",
        "-q:v", "1",
        str(output_png),
    ]
    try:
        subprocess.run(cmd, check=True, capture_output=True)
    except subprocess.CalledProcessError as exc:
        log.error("ffmpeg last-frame extraction failed for %s: %s",
                  video_path.name, exc.stderr.decode(errors="replace")[:200])
        return None

    if not output_png.exists() or output_png.stat().st_size < 100:
        log.error("Last-frame PNG missing after ffmpeg run: %s", output_png)
        return None
    return output_png


def _concat_video_parts(parts: List[Path], output: Path) -> Path | None:
    """
    Concatenate several video parts into a single clip using ffmpeg's
    concat demuxer. Stream-copy only — no re-encode — so this is fast
    and lossless.

    Returns the output path on success, None on failure.
    """
    if not parts:
        return None
    if len(parts) == 1:
        # Nothing to concat — just copy the single part to the target name
        if parts[0] != output:
            shutil.copy2(parts[0], output)
        return output

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".txt", delete=False, encoding="utf-8"
    ) as f:
        list_file = Path(f.name)
        for p in parts:
            # ffmpeg concat demuxer requires forward slashes + escaped quotes
            f.write(f"file '{str(p).replace(chr(92), '/')}'\n")

    try:
        cmd = [
            config.FFMPEG_PATH,
            "-y", "-hide_banner", "-loglevel", "error",
            "-f", "concat", "-safe", "0",
            "-i", str(list_file),
            "-c", "copy",
            str(output),
        ]
        subprocess.run(cmd, check=True, capture_output=True)
    except subprocess.CalledProcessError as exc:
        log.error("ffmpeg concat failed: %s",
                  exc.stderr.decode(errors="replace")[:200])
        return None
    finally:
        try:
            list_file.unlink()
        except Exception:
            pass

    return output if output.exists() else None


def _plan_chunks(total_duration: float, chunk_duration: float) -> List[float]:
    """
    Split a scene's total duration into chunk durations that sum to total.

    The last chunk absorbs any remainder so short tails don't become their
    own wasted LTX call. Minimum chunk size is 1.0s; if the total is below
    chunk_duration, returns a single full-length chunk.
    """
    if total_duration <= chunk_duration + 0.5:
        return [total_duration]
    n_full = int(total_duration // chunk_duration)
    remainder = total_duration - (n_full * chunk_duration)
    chunks = [chunk_duration] * n_full
    if remainder >= 1.0:
        chunks.append(remainder)
    elif chunks:
        # Fold tiny remainder into the last chunk instead of a separate call
        chunks[-1] += remainder
    return chunks


# ---------------------------------------------------------------------------
# Backend adapter protocol – any ia2v backend must implement this
# ---------------------------------------------------------------------------

class IA2VBackend(Protocol):
    """Protocol for ia2v backend adapters."""

    def generate_clip(
        self,
        image_path: Path,
        prompt: str,
        audio_path: Path,
        audio_start: float,
        audio_duration: float,
        output_path: Path,
        seed: int = 0,
        **kwargs,
    ) -> Path | None:
        """Generate a video clip from an image + audio segment."""
        ...


# ---------------------------------------------------------------------------
# Handoff manifest builder
# ---------------------------------------------------------------------------

def build_handoff(
    state: Dict[str, Any],
    scene_ids: List[str] | None = None,
) -> List[Dict[str, Any]]:
    """
    Build ia2v handoff manifests for all (or specified) scenes.

    Each manifest bundles:
    - selected image path
    - scene timing
    - prompt text
    - motion/camera notes
    - audio segment info
    - output target path

    Returns list of manifest dicts, also saved per-scene.
    """
    scenes = state.get("scenes", [])
    song_path = state.get("master_audio_path") or state.get("song_path")
    manifests = []

    # In continuous_video_mode we only need a keyframe for scene 1 — every
    # later scene will start from the last frame of the previous scene's
    # clip at execute time. So we include scenes without selected_image
    # in the manifest but with a placeholder image path.
    continuous = bool(config.get("continuous_video_mode", False))

    for scene in scenes:
        sid = scene.get("scene_id")
        if scene_ids and sid not in scene_ids:
            continue

        selected_img = scene.get("selected_image")
        if not selected_img and not continuous:
            log.warning("Scene %s has no selected image – skipping handoff", sid)
            continue

        scene_d = pm.scene_dir(state, sid)
        ia2v_dir = scene_d / "ia2v_ready"
        ia2v_dir.mkdir(parents=True, exist_ok=True)

        # Copy selected image to ia2v_ready/ (only if we actually have one)
        if selected_img:
            img_src = pm.resolve_path(state, selected_img)
            img_dest = ia2v_dir / img_src.name
            if img_src.exists() and img_src != img_dest:
                shutil.copy2(img_src, img_dest)
        else:
            # Continuous mode, no keyframe — placeholder that execute_ia2v
            # will ignore in favor of the rolling last-frame.
            img_dest = ia2v_dir / "__continuous_chain_placeholder__.png"

        prompt_data = scene.get("prompt", {})
        if isinstance(prompt_data, str):
            prompt_data = {"prompt_text": prompt_data}

        manifest = {
            "scene_id": sid,
            "scene_number": scene.get("scene_number"),

            # Timing
            "start_time": scene.get("start", 0),
            "duration": scene.get("target_duration", scene.get("duration", 10)),
            "end_time": scene.get("end", 0),

            # Image
            "image_path": str(img_dest.relative_to(pm.project_root(state))),
            "image_absolute": str(img_dest),

            # Prompt
            "prompt_text": scene.get("prompt_text", ""),
            "prompt_structured": prompt_data,

            # Motion/camera
            "motion_intensity": prompt_data.get("motion_intensity",
                                                scene.get("recommended_motion_intensity", "medium")),
            "camera_notes": prompt_data.get("camera", "steady"),
            "transition_hint": prompt_data.get("transition_hint", "cut"),

            # Audio
            "audio_path": song_path,
            "audio_start_time": scene.get("start", 0),
            "audio_duration": scene.get("target_duration", scene.get("duration", 10)),

            # Output
            "output_path": str(
                (scene_d / f"{sid}_clip.mp4").relative_to(pm.project_root(state))
            ),
            "output_absolute": str(scene_d / f"{sid}_clip.mp4"),

            # Generation params
            "seed": random.randint(0, 2**32),
            "frame_count": ComfyUIClient.calc_ltx_frames(
                scene.get("target_duration", scene.get("duration", 10))
            ),
            "width": config.get("image_width", 1024),
            "height": config.get("image_height", 576),
        }

        # Save manifest
        manifest_path = ia2v_dir / "handoff_manifest.json"
        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)

        manifests.append(manifest)
        log.info("Handoff built for %s (%.1fs @ %.1fs)", sid, manifest["duration"], manifest["start_time"])

    # Save combined manifest
    combined_path = pm.resolve_path(state, "assembly/ia2v_manifests.json")
    combined_path.parent.mkdir(parents=True, exist_ok=True)
    with open(combined_path, "w", encoding="utf-8") as f:
        json.dump(manifests, f, indent=2)
    log.info("Combined handoff manifest: %d scenes → %s", len(manifests), combined_path)

    pm.save_state(state)
    return manifests


# ---------------------------------------------------------------------------
# LTX 2.3 Backend Adapter
# ---------------------------------------------------------------------------

class LTX23Backend:
    """
    ia2v backend using LTX 2.3 Image+Audio to Video via ComfyUI.
    """

    def __init__(self, client: ComfyUIClient):
        self.client = client

    def generate_clip(
        self,
        image_path: Path,
        prompt: str,
        audio_path: Path,
        audio_start: float,
        audio_duration: float,
        output_path: Path,
        seed: int = 0,
        frame_count: int = 97,
        width: int = 1024,
        height: int = 576,
        neg_prompt: str | None = None,
        **kwargs,
    ) -> Path | None:
        """Generate a video clip using LTX 2.3 ia2v workflow."""
        log.info("LTX 2.3 ia2v: %s → %s", image_path.name, output_path.name)

        # Upload image to ComfyUI
        uploaded_image = self.client.upload_image(image_path)

        # Upload audio to ComfyUI
        uploaded_audio = self.client.upload_audio(audio_path)

        # Build workflow
        wf = self.client.build_ia2v_workflow(
            prompt_text=prompt,
            neg_prompt=neg_prompt,
            seed=seed,
            image_filename=uploaded_image,
            audio_filename=uploaded_audio,
            audio_start_time=audio_start,
            audio_duration=audio_duration,
            frame_count=frame_count,
            width=width,
            height=height,
        )

        # Queue and wait
        try:
            prompt_id = self.client.queue_prompt(wf)
            history = self.client.wait_for_completion(prompt_id, timeout=900)
            result = self.client.download_output(history, output_path, output_type="video")
            if result:
                log.info("Clip generated: %s", output_path)
                return output_path
            else:
                log.error("No video output from ia2v generation")
                return None
        except Exception as exc:
            log.error("ia2v generation failed: %s", exc)
            return None


# ---------------------------------------------------------------------------
# Stub backend (for testing without ComfyUI)
# ---------------------------------------------------------------------------

class StubBackend:
    """
    Stub ia2v backend that creates placeholder files.
    Useful for testing the pipeline without actual generation.
    """

    def generate_clip(
        self,
        image_path: Path,
        prompt: str,
        audio_path: Path,
        audio_start: float,
        audio_duration: float,
        output_path: Path,
        seed: int = 0,
        **kwargs,
    ) -> Path | None:
        log.info("[STUB] Would generate clip: %s → %s (%.1fs)",
                 image_path.name, output_path.name, audio_duration)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            f"STUB VIDEO\nimage={image_path}\nprompt={prompt[:100]}\n"
            f"start={audio_start}\nduration={audio_duration}\nseed={seed}\n"
        )
        return output_path


# ---------------------------------------------------------------------------
# Execute ia2v for all scenes
# ---------------------------------------------------------------------------

def execute_ia2v(
    state: Dict[str, Any],
    backend: IA2VBackend | None = None,
    scene_ids: List[str] | None = None,
) -> Dict[str, Optional[Path]]:
    """
    Run ia2v generation for all scenes using the provided backend.

    Three modes (read from config):

    * Default: each scene is one LTX call using its own selected keyframe.
      Scene duration → single LTX frame_count.

    * extend_scene_mode: within a scene, break the generation into chunks
      of extend_chunk_duration seconds each. First chunk starts from the
      scene's selected keyframe; subsequent chunks start from the last
      frame of the previous chunk (extracted via ffmpeg). Chunks are
      concatenated into the scene's final clip.

    * continuous_video_mode: stacks on top of the above. Only scene 1 uses
      a generated keyframe; every later scene starts from the last frame
      of the PREVIOUS scene's final clip, producing one unbroken visual
      chain across the whole song. Still honors per-scene prompts and
      audio slices.

    If no backend is provided, uses StubBackend (placeholder output).
    """
    if backend is None:
        log.warning("No ia2v backend provided – using stub")
        backend = StubBackend()

    extend_scene = bool(config.get("extend_scene_mode", False))
    continuous = bool(config.get("continuous_video_mode", False))
    chunk_dur = float(config.get("extend_chunk_duration", 4.0))
    target_fps = int(config.get("target_fps", 24))
    if extend_scene or continuous:
        log.info(
            "ia2v modes: extend_scene=%s  continuous_video=%s  chunk_duration=%.1fs",
            extend_scene, continuous, chunk_dur,
        )

    manifests_path = pm.resolve_path(state, "assembly/ia2v_manifests.json")
    if not manifests_path.exists():
        log.info("No handoff manifests found – building now")
        build_handoff(state, scene_ids)

    with open(manifests_path) as f:
        manifests = json.load(f)

    results: Dict[str, Optional[Path]] = {}
    song_abs = pm.resolve_path(state, state.get("master_audio_path") or state.get("song_path"))

    # Tracks the image to use as the starting frame for the NEXT scene
    # when continuous_video_mode is on. None means "use the scene's own
    # selected image" (i.e. first scene, or mode is off).
    rolling_start_frame: Optional[Path] = None

    for manifest in manifests:
        sid = manifest["scene_id"]
        if scene_ids and sid not in scene_ids:
            continue

        final_clip = Path(manifest["output_absolute"])

        # Short-circuit if the final clip already exists on disk
        if final_clip.exists() and final_clip.stat().st_size > 100:
            log.info("Scene %s clip already exists – skipping", sid)
            results[sid] = final_clip
            _update_scene_clip_state(state, sid, manifest["output_path"],
                                     manifest["duration"], "clip_generated")
            # In continuous mode we still need a rolling frame for the next
            # scene — extract from the existing clip.
            if continuous:
                next_frame_png = final_clip.with_name(f"{sid}_tail.png")
                extracted = _extract_last_frame(final_clip, next_frame_png)
                if extracted:
                    rolling_start_frame = extracted
            continue

        # Decide the starting image for this scene
        if continuous and rolling_start_frame is not None:
            scene_start_image = rolling_start_frame
            log.info("Scene %s: continuous chain — starting from previous scene's last frame",
                     sid)
        else:
            scene_start_image = Path(manifest["image_absolute"])
            if not scene_start_image.exists():
                log.error("Image missing for %s: %s", sid, scene_start_image)
                results[sid] = None
                continue

        scene_total_duration = float(manifest["duration"])
        scene_audio_start = float(manifest["audio_start_time"])
        base_seed = int(manifest.get("seed", 0))
        prompt_text = manifest["prompt_text"]
        width = manifest.get("width", 1024)
        height = manifest.get("height", 576)

        # Plan the chunks inside this scene
        if extend_scene:
            chunk_durations = _plan_chunks(scene_total_duration, chunk_dur)
        else:
            chunk_durations = [scene_total_duration]

        if len(chunk_durations) > 1:
            log.info("Scene %s: extending into %d chunks of %s",
                     sid, len(chunk_durations),
                     ", ".join(f"{d:.1f}s" for d in chunk_durations))

        # Generate each chunk, feeding last frame forward
        scene_d = pm.scene_dir(state, sid)
        parts_dir = scene_d / "ia2v_parts"
        parts_dir.mkdir(parents=True, exist_ok=True)
        generated_parts: List[Path] = []
        current_image = scene_start_image
        current_offset = 0.0
        chunk_failed = False

        for i, dur in enumerate(chunk_durations):
            part_path = parts_dir / f"{sid}_part_{i + 1:02d}.mp4"
            frames = ComfyUIClient.calc_ltx_frames(dur, fps=target_fps)
            part_clip = backend.generate_clip(
                image_path=current_image,
                prompt=prompt_text,
                audio_path=song_abs,
                audio_start=scene_audio_start + current_offset,
                audio_duration=dur,
                output_path=part_path,
                seed=base_seed + i,
                frame_count=frames,
                width=width,
                height=height,
            )
            if not part_clip or not part_clip.exists():
                log.error("Scene %s chunk %d failed", sid, i + 1)
                chunk_failed = True
                break

            generated_parts.append(part_clip)
            current_offset += dur

            # Prepare the next starting image (always extract for intra-scene
            # chunks; for continuous cross-scene we also need the final tail)
            if i < len(chunk_durations) - 1:
                next_image_png = parts_dir / f"{sid}_part_{i + 1:02d}_tail.png"
                extracted = _extract_last_frame(part_clip, next_image_png)
                if not extracted:
                    log.error("Scene %s: last-frame extraction failed after chunk %d",
                              sid, i + 1)
                    chunk_failed = True
                    break
                current_image = extracted

        if chunk_failed or not generated_parts:
            results[sid] = None
            _update_scene_clip_state(state, sid, None, None, "clip_failed")
            rolling_start_frame = None  # break the continuous chain on failure
            continue

        # Concat parts into the scene's final clip (stream-copy, no re-encode)
        concat_result = _concat_video_parts(generated_parts, final_clip)
        if not concat_result:
            log.error("Scene %s: concat of %d parts failed",
                      sid, len(generated_parts))
            results[sid] = None
            _update_scene_clip_state(state, sid, None, None, "clip_failed")
            rolling_start_frame = None
            continue

        results[sid] = final_clip
        _update_scene_clip_state(state, sid, manifest["output_path"],
                                 scene_total_duration, "clip_generated")

        # For continuous mode: extract the tail of the FINAL stitched clip
        # so the next scene can start from it.
        if continuous:
            tail_png = scene_d / f"{sid}_tail.png"
            extracted = _extract_last_frame(final_clip, tail_png)
            if extracted:
                rolling_start_frame = extracted
            else:
                log.warning("Scene %s: could not extract tail for continuous chain",
                            sid)
                rolling_start_frame = None

    pm.save_state(state)
    log.info("ia2v execution complete: %d/%d clips generated",
             sum(1 for v in results.values() if v), len(results))
    return results


def _update_scene_clip_state(
    state: Dict[str, Any],
    scene_id: str,
    clip_path: Optional[str],
    actual_duration: Optional[float],
    status: str,
) -> None:
    """Set clip-related fields on the matching scene entry."""
    for scene in state.get("scenes", []):
        if scene.get("scene_id") == scene_id:
            if clip_path is not None:
                scene["clip_path"] = clip_path
            if actual_duration is not None:
                scene["actual_duration"] = actual_duration
            scene["status"] = status
            return
