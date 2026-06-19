"""
Image Batch Ingest & Vision Ranking – ingests candidate images for each
scene (either generated via ComfyUI or imported from a folder), then uses
a vision-capable model to rank and select the best images.

Scoring is multi-axis: subject consistency, style match, composition,
scene relevance, motion potential, transition compatibility.

Output: per-scene candidate_images/, selected_images/, rankings in scene_meta.json
"""

from __future__ import annotations

import json
import logging
import random
import re
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional

from . import config
from . import project_manager as pm
from . import llm_backend as llm
from .comfyui_client import ComfyUIClient

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# System prompts for vision ranking
# ---------------------------------------------------------------------------

_RANKING_SYSTEM = """\
You are a music video director choosing the best image for a scene.
You will see multiple candidate images. Pick the BEST one.

Return ONLY valid JSON:
{"best": N, "reason": "one sentence why"}

Where N is the candidate number (1, 2, 3, etc).
Pick based on: subject match, visual style, composition, and animation potential.
"""


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def generate_keyframes(
    state: Dict[str, Any],
    client: ComfyUIClient,
    scene_ids: List[str] | None = None,
) -> Dict[str, List[Dict[str, Any]]]:
    """
    Generate candidate keyframe images for scenes using Z-Image Turbo via ComfyUI.

    Parameters
    ----------
    state : dict
        Project state.
    client : ComfyUIClient
        Active ComfyUI connection.
    scene_ids : list, optional
        Specific scene IDs to generate for. If None, generates for all.

    Returns
    -------
    dict mapping scene_id → list of candidate info dicts
    """
    scenes = state.get("scenes", [])
    use_openrouter = llm.is_openrouter_image_active()
    continuous = bool(config.get("continuous_video_mode", False))

    # ------------------------------------------------------------------
    # Flux 2 with character references — picks THIS path when:
    #   1. the user ticked 'Use Flux 2 keyframes' in the GUI,
    #   2. a ComfyUI client is live (Flux 2 runs through ComfyUI),
    #   3. the project has a populated characters.json with at least
    #      one character that has reference images on disk.
    #
    # If any of those are false, we fall back to the existing Z-Image
    # Turbo / OpenRouter branches below. The Flux 2 path always uses
    # 1 candidate per scene (the refs keep results consistent, multi-
    # sampling hurts more than it helps and costs GPU time).
    # ------------------------------------------------------------------
    from . import character_manager as chmgr  # local import to avoid a cycle
    use_flux2 = bool(config.get("use_flux2_keyframes", False))
    use_kontext = bool(config.get("use_flux_kontext_keyframes", False))
    want_refs = use_flux2 or use_kontext
    project_chars = chmgr.load_characters(state) if want_refs else []
    chars_with_refs = [c for c in project_chars if c.get("reference_paths")]
    ref_ready = want_refs and client is not None and bool(chars_with_refs)

    # Which reference-capable backend wins. Kontext (12B) is preferred over
    # Flux 2 (32B) when both are enabled — it's the faster model.
    ref_backend = None
    if ref_ready:
        ref_backend = "kontext" if use_kontext else "flux2"

    if want_refs and not ref_ready:
        reasons = []
        if client is None:
            reasons.append("no ComfyUI client (tick 'Use ComfyUI')")
        if not chars_with_refs:
            reasons.append("no characters with reference images "
                           "(run character_setup stage first)")
        log.warning("Reference-based keyframes are ON (%s) but falling back to "
                    "default path: %s",
                    "kontext" if use_kontext else "flux2", "; ".join(reasons))

    if ref_ready:
        candidates_per = 1  # refs keep results consistent → 1 shot per scene
        _ref_count = sum(len(c.get("reference_paths", [])) for c in chars_with_refs)
        if ref_backend == "kontext":
            log.info("Image backend: Flux.1 Kontext (%s) + %d character reference(s)",
                     config.get("flux_kontext_unet_name"), _ref_count)
        else:
            log.info("Image backend: Flux 2 (%s) + %d character reference(s)",
                     config.get("flux2_unet_name"), _ref_count)
    elif use_openrouter:
        candidates_per = 1  # Only 1 per scene via API to save money
        log.info("Image backend: OpenRouter API (%s) – 1 candidate per scene "
                 "(OpenRouter Image is enabled, so it overrides ComfyUI for keyframes)",
                 config.get("openrouter_image_model"))
    else:
        candidates_per = config.get("image_candidates_per_scene", 4)
        if client is None:
            log.warning("Image backend: none – no ComfyUI client and OpenRouter Image disabled. "
                        "Keyframe generation will fail. Enable OpenRouter Image or tick 'Use ComfyUI'.")
        else:
            log.info("Image backend: ComfyUI (Z-Image Turbo) – %d candidate(s) per scene",
                     candidates_per)

    if continuous:
        log.info("continuous_video_mode ON — only generating keyframe for the FIRST scene; "
                 "scenes 2..N will chain from the previous clip's last frame")

    # ----- Pre-upload all character reference images to ComfyUI input/ -----
    # The upload cache keys by absolute local path so the same ref gets
    # uploaded exactly once, even when multiple scenes share it.
    ref_uploaded_by_path: Dict[str, str] = {}
    if ref_ready:
        project_root = pm.project_root(state)
        for char in chars_with_refs:
            for rel in char.get("reference_paths", []):
                abs_path = project_root / rel
                if abs_path.exists():
                    try:
                        uploaded = client.upload_image_cached(abs_path)
                        ref_uploaded_by_path[str(abs_path.resolve())] = uploaded
                    except Exception as exc:
                        log.warning("Failed to upload character ref %s: %s",
                                    abs_path.name, exc)
        log.info("%s: uploaded %d unique character reference image(s) to ComfyUI input/",
                 ref_backend, len(ref_uploaded_by_path))

    results = {}

    # Determine which scene counts as "first" — lowest scene_number with a
    # prompt. We don't hard-code scene_001 because resume-from-partial might
    # start elsewhere.
    first_scene_id = None
    for sc in sorted(scenes, key=lambda s: s.get("scene_number", 0)):
        if sc.get("prompt_text") or sc.get("prompt"):
            first_scene_id = sc.get("scene_id")
            break

    for scene in scenes:
        sid = scene.get("scene_id")
        if scene_ids and sid not in scene_ids:
            continue

        # Skip if already has selected image
        if scene.get("selected_image"):
            log.info("Scene %s already has selected image – skipping", sid)
            continue

        # Continuous mode: only the first scene gets a real keyframe
        if continuous and sid != first_scene_id:
            log.info("Scene %s: skipped (continuous_video_mode — will chain from previous clip)",
                     sid)
            continue

        prompt_text = scene.get("prompt_text", "")
        if not prompt_text:
            prompt_text = scene.get("prompt", {}).get("prompt_text", "cinematic scene")

        scene_d = pm.scene_dir(state, sid)
        candidates_dir = scene_d / "candidate_images"
        candidates_dir.mkdir(parents=True, exist_ok=True)

        # --------------------------------------------------------------
        # Resume-from-disk check: if this scene already has all of its
        # candidate PNGs on disk (non-empty files), treat it as already
        # generated and skip the image-gen work entirely. The disk is the
        # source of truth — state["keyframe_candidates"] might be empty
        # or stale after a mid-run restart (exactly the scenario the user
        # is currently in, swapping Q2_K → Q4_K_M partway through).
        # --------------------------------------------------------------
        existing_on_disk: List[Dict[str, Any]] = []
        for c in range(candidates_per):
            pth = candidates_dir / f"candidate_{c + 1:02d}.png"
            if pth.exists() and pth.stat().st_size > 0:
                existing_on_disk.append({
                    "candidate": c + 1,
                    "path": str(pth.relative_to(pm.project_root(state))),
                    "status": "generated",
                    "source": "preexisting",
                })
        if len(existing_on_disk) >= candidates_per:
            log.info("Scene %s: %d/%d candidate(s) already on disk — "
                     "skipping image gen (reusing existing files)",
                     sid, len(existing_on_disk), candidates_per)
            scene["keyframe_candidates"] = existing_on_disk
            results[sid] = existing_on_disk
            pm.save_state(state)
            continue

        log.info("Generating %d keyframe candidate(s) for %s", candidates_per, sid)

        # Seed the per-candidate list with anything already on disk so we
        # don't overwrite partial progress from an earlier run.
        candidates = list(existing_on_disk)
        existing_nums = {c["candidate"] for c in existing_on_disk}

        for c in range(candidates_per):
            if (c + 1) in existing_nums:
                log.info("  Candidate %d already on disk — skipping", c + 1)
                continue
            seed = random.randint(0, 2**32)
            dest = candidates_dir / f"candidate_{c + 1:02d}.png"
            try:
                if ref_ready:
                    # Reference-capable path (Flux 2 OR Flux.1 Kontext)
                    if ref_backend == "kontext":
                        max_refs = config.get("flux_kontext_max_refs_per_scene", 4)
                    else:
                        max_refs = config.get("flux2_max_refs_per_scene", 10)
                    ref_paths = chmgr.select_refs_for_scene(
                        state, scene, max_refs=max_refs,
                    )
                    ref_filenames: List[str] = []
                    for rp in ref_paths:
                        key = str(Path(rp).resolve())
                        fname = ref_uploaded_by_path.get(key)
                        if fname:
                            ref_filenames.append(fname)
                    log.info("  Scene %s: %d ref(s) selected for %s",
                             sid, len(ref_filenames), ref_backend)
                    if ref_backend == "kontext":
                        wf = client.build_flux_kontext_keyframe_workflow(
                            prompt_text=prompt_text,
                            seed=seed,
                            ref_image_filenames=ref_filenames,
                            width=config.get("image_width", 1024),
                            height=config.get("image_height", 576),
                            filename_prefix=f"kontext_kf_{sid}",
                        )
                    else:
                        wf = client.build_flux2_keyframe_workflow(
                            prompt_text=prompt_text,
                            seed=seed,
                            ref_image_filenames=ref_filenames,
                            width=config.get("image_width", 1024),
                            height=config.get("image_height", 576),
                            filename_prefix=f"flux2_kf_{sid}",
                        )
                    prompt_id = client.queue_prompt(wf)
                    history = client.wait_for_completion(prompt_id)
                    downloaded = client.download_output(history, dest, output_type="image")
                elif use_openrouter:
                    # Generate via OpenRouter image API
                    downloaded = llm.generate_image_openrouter(
                        prompt=prompt_text,
                        dest_path=dest,
                        width=config.get("image_width", 1024),
                        height=config.get("image_height", 576),
                    )
                else:
                    # Generate via local ComfyUI (Z-Image Turbo)
                    if client is None:
                        raise RuntimeError("No ComfyUI client available")
                    wf = client.build_keyframe_workflow(
                        prompt_text=prompt_text,
                        seed=seed,
                        width=config.get("image_width", 1024),
                        height=config.get("image_height", 576),
                    )
                    prompt_id = client.queue_prompt(wf)
                    history = client.wait_for_completion(prompt_id)
                    downloaded = client.download_output(history, dest, output_type="image")

                if downloaded:
                    candidates.append({
                        "candidate": c + 1,
                        "path": str(dest.relative_to(pm.project_root(state))),
                        "seed": seed,
                        "status": "generated",
                    })
                    log.info("  Candidate %d generated: %s", c + 1, dest.name)
                else:
                    candidates.append({"candidate": c + 1, "status": "failed", "seed": seed})
            except Exception as exc:
                log.error("  Candidate %d failed: %s", c + 1, exc)
                candidates.append({"candidate": c + 1, "status": "failed", "error": str(exc)})

        scene["keyframe_candidates"] = candidates
        results[sid] = candidates

    pm.save_state(state)
    return results


def ingest_from_folder(
    state: Dict[str, Any],
    source_folder: Path,
    scene_id: str | None = None,
) -> Dict[str, List[Dict[str, Any]]]:
    """
    Import images from an external folder into scene candidate_images/.

    If scene_id is provided, all images go to that scene.
    Otherwise, images are distributed across scenes by filename pattern
    (e.g., scene_001_img_01.png) or evenly.
    """
    source = Path(source_folder)
    if not source.exists():
        raise FileNotFoundError(f"Source folder not found: {source}")

    image_exts = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
    images = sorted(f for f in source.iterdir() if f.suffix.lower() in image_exts)
    if not images:
        log.warning("No images found in %s", source)
        return {}

    log.info("Ingesting %d images from %s", len(images), source)
    scenes = state.get("scenes", [])
    results = {}

    if scene_id:
        # All images go to one scene
        scene = next((s for s in scenes if s.get("scene_id") == scene_id), None)
        if not scene:
            raise ValueError(f"Scene {scene_id} not found")
        candidates = _copy_images_to_scene(state, scene, images)
        results[scene_id] = candidates
    else:
        # Try to match by filename, otherwise distribute evenly
        matched = _match_images_to_scenes(images, scenes)
        if matched:
            for sid, img_list in matched.items():
                scene = next((s for s in scenes if s.get("scene_id") == sid), None)
                if scene:
                    candidates = _copy_images_to_scene(state, scene, img_list)
                    results[sid] = candidates
        else:
            # Even distribution
            per_scene = max(1, len(images) // len(scenes))
            for i, scene in enumerate(scenes):
                start = i * per_scene
                end = start + per_scene if i < len(scenes) - 1 else len(images)
                batch = images[start:end]
                if batch:
                    sid = scene.get("scene_id")
                    candidates = _copy_images_to_scene(state, scene, batch)
                    results[sid] = candidates

    pm.save_state(state)
    log.info("Ingested images for %d scenes", len(results))
    return results


def rank_and_select(
    state: Dict[str, Any],
    creative_treatment: Dict[str, Any],
    scene_ids: List[str] | None = None,
    prev_scene_image: Path | None = None,
) -> Dict[str, Dict[str, Any]]:
    """
    Rank candidate images for each scene using a single comparative vision call.
    Shows all candidates at once and asks the LLM to pick the best.

    Returns dict mapping scene_id → selection info.
    """
    scenes = state.get("scenes", [])
    visual_style = creative_treatment.get("visual_style", "cinematic")
    selections = {}

    for i, scene in enumerate(scenes):
        sid = scene.get("scene_id")
        if scene_ids and sid not in scene_ids:
            continue

        candidates = scene.get("keyframe_candidates", [])
        valid_candidates = [c for c in candidates if c.get("status") == "generated" and c.get("path")]
        if not valid_candidates:
            log.warning("Scene %s has no valid candidates – skipping ranking", sid)
            continue

        log.info("Ranking %d candidates for %s", len(valid_candidates), sid)

        # Resolve all image paths
        img_paths = []
        for cand in valid_candidates:
            p = pm.resolve_path(state, cand["path"])
            if p.exists():
                img_paths.append(p)

        if not img_paths:
            log.warning("No valid image files for %s", sid)
            continue

        # Single comparative vision call with all candidates
        best_idx = _pick_best_image(img_paths, scene, visual_style)

        best_cand = valid_candidates[best_idx] if best_idx < len(valid_candidates) else valid_candidates[0]

        # Copy to selected_images/
        src = pm.resolve_path(state, best_cand["path"])
        scene_d = pm.scene_dir(state, sid)
        dest = scene_d / "selected_images" / src.name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dest)

        scene["selected_image"] = str(dest.relative_to(pm.project_root(state)))
        scene["image_ranking"] = [
            {"candidate": c["candidate"], "selected": c is best_cand}
            for c in valid_candidates
        ]
        selections[sid] = {
            "selected": best_cand["candidate"],
            "path": scene["selected_image"],
            "total_candidates": len(valid_candidates),
        }
        log.info("  Selected candidate %d", best_cand["candidate"])

    pm.save_state(state)
    return selections


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _copy_images_to_scene(
    state: Dict[str, Any],
    scene: Dict[str, Any],
    images: List[Path],
) -> List[Dict[str, Any]]:
    """Copy images to scene's candidate_images/ directory."""
    sid = scene.get("scene_id")
    candidates_dir = pm.scene_dir(state, sid) / "candidate_images"
    candidates_dir.mkdir(parents=True, exist_ok=True)

    candidates = []
    for i, img in enumerate(images):
        dest = candidates_dir / f"candidate_{i + 1:02d}{img.suffix}"
        shutil.copy2(img, dest)
        candidates.append({
            "candidate": i + 1,
            "path": str(dest.relative_to(pm.project_root(state))),
            "status": "generated",
            "source": str(img),
        })

    scene["keyframe_candidates"] = candidates
    log.info("Imported %d images for %s", len(candidates), sid)
    return candidates


def _match_images_to_scenes(
    images: List[Path],
    scenes: List[Dict[str, Any]],
) -> Dict[str, List[Path]] | None:
    """Try to match images to scenes by filename pattern."""
    import re
    matched: Dict[str, List[Path]] = {}
    scene_ids = {s.get("scene_id") for s in scenes}

    for img in images:
        # Look for scene_NNN pattern in filename
        m = re.search(r"scene[_-]?(\d{1,3})", img.stem, re.IGNORECASE)
        if m:
            num = int(m.group(1))
            sid = f"scene_{num:03d}"
            if sid in scene_ids:
                matched.setdefault(sid, []).append(img)

    # Only return if we matched a meaningful portion
    if len(matched) >= len(scenes) * 0.5:
        return matched
    return None


def _pick_best_image(
    image_paths: List[Path],
    scene: Dict[str, Any],
    visual_style: str,
) -> int:
    """
    Show all candidate images to the vision model in a single call
    and ask it to pick the best one.  Returns 0-based index.

    Uses a simple numbered-choice prompt to avoid JSON parsing issues
    with vision models.
    """
    if len(image_paths) == 1:
        return 0

    scene_desc = (
        f"Scene: {scene.get('scene_id')}\n"
        f"Purpose: {scene.get('purpose', '')}\n"
        f"Energy: {scene.get('energy', 'medium')}\n"
        f"Prompt: {scene.get('prompt_text', '')}\n"
        f"Visual style: {visual_style}"
    )

    prompt = (
        f"You are shown {len(image_paths)} candidate images for a music video scene.\n"
        f"Image 1 is the first image, image 2 is the second, etc.\n\n"
        f"Scene requirements:\n{scene_desc}\n\n"
        f"Which image is the BEST match for this scene?\n"
        f"Consider: subject match, visual style, composition, and animation potential.\n\n"
        f"Reply with ONLY the image number (e.g. 1, 2, 3, or 4). Nothing else."
    )

    try:
        response = llm.chat_vision(
            prompt,
            image_paths=image_paths,
            system="You are a music video director selecting the best image. Reply with ONLY a single number.",
            temperature=0.1,
            max_tokens=16,
        )
        # Extract the number from the response
        text = response.strip()
        match = re.search(r'(\d+)', text)
        if match:
            idx = int(match.group(1)) - 1  # convert 1-based to 0-based
            if 0 <= idx < len(image_paths):
                log.info("  Vision model picked candidate %d", idx + 1)
                return idx
    except Exception as exc:
        log.warning("Vision ranking failed: %s – picking candidate 1", exc)

    # Fallback: pick first candidate
    return 0
