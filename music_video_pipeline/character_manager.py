"""
Character Manager – extracts the cast from the creative treatment and
generates per-character reference portraits. These references are then
fed into the Flux 2 keyframe workflow (via chained ``ReferenceLatent``
nodes) so that every scene's keyframe keeps the same characters visually
consistent across the whole video.

Output layout under the project root:

    characters/
    ├── characters.json                 ← manifest consumed by image_ingest
    └── <char_id>/
        ├── ref_01.png                  ← portrait references
        ├── ref_02.png
        └── ref_03.png

The reference images themselves are produced by whichever image backend is
currently active (Z-Image Turbo via ComfyUI, OpenRouter image API, or the
future Flux 2 txt2img fallback) — we just drive it through the existing
``comfyui_client.build_keyframe_workflow`` / ``llm.generate_image_openrouter``
helpers so we don't duplicate plumbing.

Flux 2 natively supports up to 10 reference images per generation (Black
Forest Labs official spec). ``select_refs_for_scene`` round-robins across
the characters whose names appear in a given scene's prompt_text; if none
match, it falls back to using every character (capped at 10).
"""

from __future__ import annotations

import json
import logging
import random
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

from . import config
from . import project_manager as pm
from . import llm_backend as llm

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Extraction
# ---------------------------------------------------------------------------

def _slug(s: str) -> str:
    """Convert a character name into a safe filesystem / JSON id."""
    out = re.sub(r"[^a-zA-Z0-9]+", "_", s.strip().lower())
    out = out.strip("_")
    return out or "character"


def _extract_name(description: str) -> str:
    """
    Pull a short display name out of the subject_suggestions string.

    creative_director tends to emit strings like
        "Maya, a 20-something graffiti artist with short green hair..."
    so the first token before a comma is usually the name. If the string
    starts with a descriptor ("A young woman with ..."), use the first
    3 words instead.
    """
    s = description.strip()
    if "," in s:
        head = s.split(",", 1)[0].strip()
        if len(head) <= 30 and head:
            return head
    # Fall back to the first few alphabetic words
    words = [w for w in re.split(r"\s+", s) if w]
    return " ".join(words[:3])[:30] or "character"


def extract_characters(treatment: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    Build a structured character list from ``creative_treatment.subject_suggestions``.

    Each character dict has: ``id``, ``name``, ``description``, ``aliases``,
    ``reference_paths`` (empty until references are generated). Duplicate
    ids are auto-suffixed so two "Maya"s don't collide on disk.
    """
    subjects = treatment.get("subject_suggestions", [])
    if not subjects:
        log.warning("No subject_suggestions in creative treatment — "
                    "no characters will be built")
        return []

    chars: List[Dict[str, Any]] = []
    seen_ids: set[str] = set()
    for sub in subjects:
        if not isinstance(sub, str) or not sub.strip():
            continue
        name = _extract_name(sub)
        cid = _slug(name)
        if cid in seen_ids:
            i = 2
            while f"{cid}_{i}" in seen_ids:
                i += 1
            cid = f"{cid}_{i}"
        seen_ids.add(cid)

        # Aliases: words that look like proper-noun references to this
        # character (first name, any other capitalised single words in the
        # description). Used by select_refs_for_scene to match scene text.
        aliases = {name.lower()}
        for tok in re.findall(r"\b[A-Z][a-z]+\b", sub):
            if len(tok) >= 3:
                aliases.add(tok.lower())

        chars.append({
            "id": cid,
            "name": name,
            "description": sub.strip(),
            "aliases": sorted(aliases),
            "reference_paths": [],
        })

    log.info("Extracted %d characters from treatment: %s",
             len(chars), ", ".join(c["name"] for c in chars))
    return chars


# ---------------------------------------------------------------------------
# Reference generation
# ---------------------------------------------------------------------------

# Three angle / framing variants give Flux 2 a reasonable view spread
# without burning a ton of image-gen credits per character.
_REF_VARIANTS = [
    "Front-facing studio portrait of {desc}. Centered subject, clean "
    "neutral grey backdrop, three-quarters body framing, even soft "
    "studio lighting, direct eye contact with camera, sharp focus, "
    "natural skin tones and fabric textures, professional reference "
    "photograph, balanced composition, no text, no watermark, no logos.",

    "Three-quarter angle studio portrait of {desc}. Shoulder turned "
    "slightly away from camera, face toward camera, warm soft key light "
    "from the left, plain grey backdrop, waist-up framing, sharp focus, "
    "natural colors, detailed fabric textures, professional character "
    "reference photograph, no text, no watermark, no logos.",

    "Medium close-up studio portrait of {desc}. Upper body, head and "
    "shoulders only, direct gaze at camera, cool rim light from behind, "
    "plain grey backdrop, soft fill light on face, sharp focus, natural "
    "colors, detailed skin and fabric textures, reference-quality "
    "character photograph, no text, no watermark, no logos.",
]


def generate_character_references(
    state: Dict[str, Any],
    characters: List[Dict[str, Any]],
    client,  # Optional[ComfyUIClient]
    refs_per_char: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """
    For each character, generate N portrait references. Mutates the
    character dicts in place (populating ``reference_paths``) and
    returns the same list.

    Backend routing matches ``image_ingest.generate_keyframes``:

      1. ``llm.is_openrouter_image_active()`` → OpenRouter image API
         (typically google/gemini-2.5-flash-image).
      2. Otherwise, local Z-Image Turbo via the ComfyUI client's
         ``build_keyframe_workflow``. Requires a live client.
    """
    if not characters:
        return characters

    use_openrouter = llm.is_openrouter_image_active()
    if not use_openrouter and client is None:
        raise RuntimeError(
            "character_setup needs Z-Image Turbo (ComfyUI) or OpenRouter "
            "image API to generate references. Tick 'Use ComfyUI' or "
            "enable OpenRouter Image in the GUI, then re-run from "
            "character_setup in the Start From Stage dropdown."
        )

    n = max(1, int(refs_per_char or config.get("flux2_ref_per_character", 3)))
    log.info("Generating %d reference image(s) per character via %s",
             n, "OpenRouter" if use_openrouter else "ComfyUI (Z-Image Turbo)")

    project_root = pm.project_root(state)
    chars_root = project_root / "characters"
    chars_root.mkdir(parents=True, exist_ok=True)

    # Square-ish portrait resolution — characters read better at 1:1 than at
    # the project's default 16:9 scene resolution.
    ref_w = config.get("image_width", 1024)
    ref_h = ref_w  # square

    for char in characters:
        cid = char["id"]
        desc = char["description"]
        char_dir = chars_root / cid
        char_dir.mkdir(parents=True, exist_ok=True)

        rel_paths: List[str] = list(char.get("reference_paths", []))
        for i in range(n):
            variant = _REF_VARIANTS[i % len(_REF_VARIANTS)]
            prompt = variant.format(desc=desc)
            dest = char_dir / f"ref_{i + 1:02d}.png"

            if dest.exists() and dest.stat().st_size > 0:
                log.info("  %s ref %d already exists — keeping", char["name"], i + 1)
                rel = str(dest.relative_to(project_root)).replace("\\", "/")
                if rel not in rel_paths:
                    rel_paths.append(rel)
                continue

            log.info("  %s: generating ref %d/%d", char["name"], i + 1, n)
            try:
                if use_openrouter:
                    out = llm.generate_image_openrouter(
                        prompt=prompt,
                        dest_path=dest,
                        width=ref_w,
                        height=ref_h,
                    )
                else:
                    seed = random.randint(0, 2**32 - 1)
                    wf = client.build_keyframe_workflow(
                        prompt_text=prompt,
                        seed=seed,
                        width=ref_w,
                        height=ref_h,
                    )
                    prompt_id = client.queue_prompt(wf)
                    history = client.wait_for_completion(prompt_id)
                    out = client.download_output(history, dest, output_type="image")

                if out and dest.exists() and dest.stat().st_size > 0:
                    rel = str(dest.relative_to(project_root)).replace("\\", "/")
                    rel_paths.append(rel)
                else:
                    log.warning("  %s ref %d: no output", char["name"], i + 1)
            except Exception as exc:
                log.warning("  %s ref %d failed: %s", char["name"], i + 1, exc)

        char["reference_paths"] = rel_paths
        log.info("  %s: %d/%d references produced", char["name"], len(rel_paths), n)

    return characters


# ---------------------------------------------------------------------------
# Manifest persistence
# ---------------------------------------------------------------------------

def manifest_path(state: Dict[str, Any]) -> Path:
    return pm.project_root(state) / "characters" / "characters.json"


def save_manifest(state: Dict[str, Any], characters: List[Dict[str, Any]]) -> Path:
    """Write the characters.json manifest. Also mirrors into state."""
    path = manifest_path(state)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"characters": characters}, f, indent=2)
    state["characters"] = characters
    pm.save_state(state)
    return path


def load_characters(state: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Load characters.json if present, else return []."""
    path = manifest_path(state)
    if not path.exists():
        return []
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        chars = data.get("characters", [])
        return chars if isinstance(chars, list) else []
    except Exception as exc:
        log.warning("Failed to load %s: %s", path, exc)
        return []


# ---------------------------------------------------------------------------
# Scene → references mapping
# ---------------------------------------------------------------------------

def select_refs_for_scene(
    state: Dict[str, Any],
    scene: Dict[str, Any],
    max_refs: Optional[int] = None,
) -> List[Path]:
    """
    Pick the reference images that should be fed into this scene's
    Flux 2 keyframe generation.

    Strategy:
      1. Load the project's character manifest.
      2. For each character, check if its name or any alias appears in
         the scene's ``prompt_text`` (case-insensitive, word-boundary).
      3. If any match → use only the matching characters' refs.
      4. If no matches → fall back to EVERY character (scene might be
         abstract, wide, or describe the cast without naming them).
      5. Round-robin across characters so each one contributes at least
         one ref before any character doubles up. Total capped at
         ``max_refs`` (default ``flux2_max_refs_per_scene``, hard max 10
         per BFL's Flux 2 spec).
    """
    cap = int(max_refs or config.get("flux2_max_refs_per_scene", 10))
    cap = max(0, min(10, cap))
    if cap == 0:
        return []

    chars = load_characters(state)
    if not chars:
        return []

    prompt_text = (scene.get("prompt_text") or "").lower()

    matching: List[Dict[str, Any]] = []
    for c in chars:
        aliases = c.get("aliases") or [c.get("name", "").lower()]
        hit = False
        for alias in aliases:
            if not alias:
                continue
            # Word-boundary match so "Al" doesn't match "Always"
            if re.search(rf"\b{re.escape(alias)}\b", prompt_text):
                hit = True
                break
        if hit:
            matching.append(c)

    if not matching:
        matching = chars  # fall back to all characters

    project_root = pm.project_root(state)
    ref_lists: List[List[Path]] = []
    for c in matching:
        paths = []
        for rp in c.get("reference_paths", []):
            p = project_root / rp
            if p.exists():
                paths.append(p)
        if paths:
            ref_lists.append(paths)

    # Round-robin selection
    selected: List[Path] = []
    idx = 0
    while len(selected) < cap:
        any_added = False
        for lst in ref_lists:
            if idx < len(lst):
                selected.append(lst[idx])
                any_added = True
                if len(selected) >= cap:
                    break
        if not any_added:
            break
        idx += 1

    return selected
