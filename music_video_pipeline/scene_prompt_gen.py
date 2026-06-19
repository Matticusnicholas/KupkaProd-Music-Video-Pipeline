"""
Scene Prompt Generator – produces per-scene visual directives suitable
for image generation, ia2v workflows, or manual reference.

Generates both structured fields AND plain-text prompts for each scene.
Prompts are designed to be compatible with smaller local LLMs when needed.

Output: scenes/scene_NNN/prompt.txt + scene_NNN/scene_meta.json
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

from . import config
from . import project_manager as pm
from . import llm_backend as llm

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# System prompts — tuned for Z-Image Turbo (local keyframe backend)
# ---------------------------------------------------------------------------
#
# Z-Image Turbo is a 6B single-stream DiT distilled to ~8 steps with
# guidance_scale=0.0. This has two big consequences for how we prompt it:
#
#   1. NEGATIVE PROMPTS ARE IGNORED. Z-Image Turbo doesn't use
#      classifier-free guidance at inference, so every constraint has to
#      be expressed positively inside prompt_text. "Not blurry" does
#      nothing; "sharp focus, crisp edges" does.
#
#   2. THE MODEL LIKES LONG, STRUCTURED PROMPTS. The sweet spot is
#      80–250 words of concrete, camera-direction-style description.
#      Max ~300 words / 512 tokens before coherence degrades.
#
# The system prompts below push the LLM to write in that shape.

_ZIMAGE_TURBO_RULES = """\
TARGET MODEL: Z-Image Turbo (local ComfyUI keyframe generator).
Z-Image Turbo rewards long, structured, concrete prompts and IGNORES negative
prompts entirely — so every quality/safety constraint must be stated
positively inside prompt_text itself.

Write prompt_text as CAMERA DIRECTION, not creative writing. Think angles,
lighting, materials, textures, and composition — not metaphor.

prompt_text MUST be 120–220 words and MUST cover these sections in order:
  1. Shot & framing: exact shot type ("medium close-up", "wide establishing",
     "over-the-shoulder", "low-angle", "overhead") + camera movement
     ("locked tripod", "slow dolly in", "handheld sway", "circular orbit").
  2. Subject: named entity/character + 2–4 concrete physical traits
     (age, build, hair, clothing, notable details). If MAIN SUBJECT(S) were
     specified in the creative direction, the subject MUST be named
     explicitly here — do not substitute a generic description.
  3. Action & pose: what the subject is physically doing right now,
     described as a single clear gesture.
  4. Environment: location, architecture, props, time of day, weather.
  5. Lighting: light sources, direction, quality (soft diffused, hard key,
     rim light, backlight, bounce, practicals), color temperature, shadows.
  6. Color palette & materials: 2–4 dominant colors + explicit material
     words ("brushed chrome", "matte wood grain", "wet cobblestone",
     "silk chiffon") so output doesn't look plastic.
  7. Style & medium: ONE coherent style — do not mix contradictory styles
     ("photorealistic anime", "oil painting 3D render" are forbidden).
  8. Quality boosters (trailing clause): always end with quality/clean-up
     language. Two kinds are allowed:
       a. Positive quality descriptors: "sharp focus, crisp detail,
          natural film grain, balanced composition, high dynamic range".
       b. Content exclusions expressed as short "no X" phrases — these
          are OK for removing scene elements: "no text, no watermark,
          no logos, no extra limbs". Z-Image Turbo's text encoder
          handles these phrases even without classifier-free guidance.
     Vary wording per scene to stay fresh but always include both kinds.

HARD CONSTRAINTS:
- Quality problems must be stated POSITIVELY, not as negations. Write
  "sharp focus" not "not blurry"; "natural anatomy" not "no deformed
  hands"; "elegant pose" not "not awkward". Only the content-exclusion
  phrases in rule 8b are allowed to use "no X" form.
- Limit to 3–5 distinct visual concepts per prompt. Do not overload.
- Replace vague words ("beautiful", "epic", "nice") with concrete visuals.
- Describe what the camera SEES, never what the scene MEANS.
- Match ONE visual style consistently; no contradictory style mashups.
- Always include explicit texture/material words or output will look
  plastic and overly smooth.
"""

_PROMPT_WRITER_SYSTEM = """\
You are a visual scene director writing keyframe prompts for a music
video. Your job: produce prompts that the local Z-Image Turbo model can
render with maximum prompt adherence.

""" + _ZIMAGE_TURBO_RULES + """

For each scene, output ONLY valid JSON with these fields:
{
  "subject": "named main focus with 2–4 concrete traits",
  "action": "what the subject is physically doing in this frame",
  "background_event": "what is happening in the background",
  "camera": "camera angle + movement (e.g. 'low-angle slow dolly in')",
  "framing": "shot type: wide, medium, close-up, extreme close-up, overhead, low-angle, etc.",
  "tone": "emotional/visual tone of the shot",
  "environment": "setting, location, weather, time of day",
  "scene_role": "what this scene accomplishes in the video's arc",
  "lighting": "light source, quality, color temperature, shadows",
  "color_dominant": "primary color or palette for this scene",
  "motion_intensity": "static, slow, moderate, fast, chaotic",
  "transition_hint": "how this scene connects to the next: cut, dissolve, morph, match-cut",
  "prompt_text": "120–220 word camera-direction paragraph following the 8 sections above, ending with positive-form quality boosters. NO negative phrasing anywhere."
}
"""

_CONTINUOUS_MODE_ADDENDUM = """\
CONTINUOUS VIDEO MODE IS ACTIVE for this project.

Every scene in this timeline is 20–30 seconds of continuous motion that
the video model (LTX 2.3 ia2v) will generate as ONE long chained clip.
The prompt you write is therefore NOT a single frozen frame — it is the
direction for a short shot sequence that unfolds across the full scene
duration. There is NO hard cut between scenes; the video flows from one
into the next in an unbroken chain. The only cuts the video can contain
are the ones YOU describe inside a single scene's prompt_text.

Because of this, in continuous mode you MAY (and should) describe motion
over time as a sequence of beats. Phrase them as sequential clauses
inside prompt_text, not as separate fields. Concrete examples:

  "The camera starts locked on her face in close-up, holds for two
   beats, then pulls back over three seconds to reveal the empty diner
   booth, then pivots into a low-angle shot of her hands gripping the
   coffee cup as the light shifts warmer..."

  "Wide establishing shot of the rain-soaked alley, slow dolly forward
   for two beats, then an internal cut to a medium shot as the figure
   turns toward the camera, then the camera tilts up to the neon sign
   overhead, ending on the sign's reflection in a puddle..."

Internal cuts, angle pivots, reframes, and action beats are ALL encouraged
inside a single scene's prompt_text. They let the video model produce
motion that stays visually interesting across 20–30 seconds without
stalling or drifting. Keep the subject(s), overall style, palette, and
lighting direction consistent across those internal beats — only the
framing / angle / action varies.

You still write 120–220 words in the 8-section structure above, but treat
Section 1 (Shot & framing) and Section 3 (Action & pose) as SEQUENCES
rather than single moments. Sections 2, 4, 5, 6, 7, 8 (Subject,
Environment, Lighting, Color+Materials, Style, Quality) describe the
SCENE-WIDE constants that hold across all the internal beats.

Transition_hint in continuous mode should describe how this scene's
MOTION continues into the next, not a cut type — the final video never
has a hard cut between scenes (e.g. "camera continues its push-in into
the next scene", "holds on the closing pose before the next scene picks
up the motion").
"""


_BATCH_PROMPT_SYSTEM = """\
You are generating Z-Image Turbo keyframe prompts for a music video.
You will receive a batch of scenes with their metadata.
You MUST generate a prompt for EVERY scene — one JSON object per scene.

""" + _ZIMAGE_TURBO_RULES + """

CRITICAL: Return a JSON ARRAY (starting with [) containing one object per
scene. Do NOT return a single object. Return [{...}, {...}, {...}] etc.
Each object has these fields:
{
  "scene_id": "the scene_id from the input",
  "subject": "named main focus with 2–4 concrete traits",
  "action": "what the subject is physically doing in this frame",
  "background_event": "...",
  "camera": "camera angle + movement",
  "framing": "shot type",
  "tone": "...",
  "environment": "...",
  "scene_role": "...",
  "lighting": "...",
  "color_dominant": "...",
  "motion_intensity": "...",
  "transition_hint": "...",
  "prompt_text": "120–220 word camera-direction paragraph (see rules above)"
}

BATCH-LEVEL RULES (in addition to the Z-Image Turbo rules above):
- Maintain visual continuity: consecutive scenes should share lighting,
  environment, and color palette unless a hard cut is marked.
- Match motion_intensity and cut_rate to the scene's energy level.
- Respect the creative treatment's visual style across the whole batch.
- If MAIN SUBJECT(S) are specified in the treatment, they MUST appear
  named explicitly in every scene's prompt_text — do not substitute.
"""


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def generate_prompts(
    state: Dict[str, Any],
    creative_treatment: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """
    Generate visual prompts for all scenes in the timeline.

    Processes scenes in batches for efficiency.  Falls back to
    per-scene generation if batch fails.

    Returns updated scene list and saves individual scene files.
    """
    scenes = state.get("scenes", [])
    if not scenes:
        raise ValueError("No scenes in state – run timeline_planner first")

    visual_style = creative_treatment.get("visual_style", "cinematic")
    treatment_type = creative_treatment.get("treatment_type", "symbolic_emotional_montage")
    motifs = creative_treatment.get("motifs", [])
    subjects = creative_treatment.get("subject_suggestions", [])
    do_not = creative_treatment.get("do_not", [])

    log.info("Generating prompts for %d scenes (style: %s)", len(scenes), visual_style)

    # When continuous_video_mode is on, each scene is a 20–30s continuous
    # shot sequence rather than a single keyframe moment. Append the
    # continuous-mode addendum to both system prompts so the LLM writes
    # motion-over-time sequences with allowed internal cuts / angle beats.
    continuous = bool(config.get("continuous_video_mode", False))
    if continuous:
        batch_system = _BATCH_PROMPT_SYSTEM + "\n\n" + _CONTINUOUS_MODE_ADDENDUM
        single_system = _PROMPT_WRITER_SYSTEM + "\n\n" + _CONTINUOUS_MODE_ADDENDUM
        log.info("===== continuous_video_mode ON =====")
        log.info("Prompt generator will allow internal cuts / angle pivots / "
                 "motion-over-time sequences inside each scene's prompt_text.")
    else:
        batch_system = _BATCH_PROMPT_SYSTEM
        single_system = _PROMPT_WRITER_SYSTEM

    # Build treatment context string
    treatment_ctx = _treatment_context(creative_treatment)

    # Inject user creative direction so character/subject requests are always visible
    user_prompt = state.get("user_prompt")
    if user_prompt:
        treatment_ctx += f"\n\nUSER CREATIVE DIRECTION:\n{user_prompt}"

    # Film school RAG — retrieve cinematography context per batch
    from .film_knowledge.rag import retrieve_film_context, build_scene_query

    # Process in batches of 8
    batch_size = 4
    all_prompts = []
    for batch_start in range(0, len(scenes), batch_size):
        batch = scenes[batch_start : batch_start + batch_size]
        log.info("Processing scenes %d–%d", batch_start + 1, batch_start + len(batch))

        # Build a combined query from all scenes in this batch so the RAG
        # retrieval reflects the batch's overall context (e.g., if the batch
        # spans verse→chorus, we get both verse and chorus technique refs).
        batch_queries = [build_scene_query(s) for s in batch]
        film_ctx = retrieve_film_context(" | ".join(batch_queries), top_k=5)
        batch_sys = batch_system + ("\n\n" + film_ctx if film_ctx else "")

        prompts = _generate_batch(batch, treatment_ctx, visual_style,
                                   system_prompt=batch_sys)
        if not prompts:
            # Full fallback: per-scene generation
            log.warning("Batch generation failed – falling back to per-scene")
            prompts = []
            for scene in batch:
                scene_film = retrieve_film_context(build_scene_query(scene), top_k=3)
                scene_sys = single_system + ("\n\n" + scene_film if scene_film else "")
                p = _generate_single(scene, treatment_ctx, visual_style, subjects,
                                      system_prompt=scene_sys)
                prompts.append(p)
        elif len(prompts) < len(batch):
            # Partial batch — fill remaining with per-scene
            log.info("Batch returned %d/%d – generating remaining individually", len(prompts), len(batch))
            for scene in batch[len(prompts):]:
                scene_film = retrieve_film_context(build_scene_query(scene), top_k=3)
                scene_sys = single_system + ("\n\n" + scene_film if scene_film else "")
                p = _generate_single(scene, treatment_ctx, visual_style, subjects,
                                      system_prompt=scene_sys)
                prompts.append(p)

        all_prompts.extend(prompts)

    # Merge prompts into scenes and save files
    for i, scene in enumerate(scenes):
        if i < len(all_prompts) and all_prompts[i]:
            prompt_data = all_prompts[i]
            scene["prompt"] = prompt_data
            scene["prompt_text"] = prompt_data.get("prompt_text", "")
        else:
            # Heuristic fallback
            scene["prompt"] = _heuristic_prompt(scene, visual_style, motifs, subjects)
            scene["prompt_text"] = scene["prompt"].get("prompt_text", "")

        # Save scene files
        _save_scene_files(state, scene)

    state["scenes"] = scenes
    pm.save_state(state)

    log.info("Scene prompts generated for %d scenes", len(scenes))
    return scenes


def regenerate_prompt(
    state: Dict[str, Any],
    scene_id: str,
    creative_treatment: Dict[str, Any],
    notes: str = "",
) -> Dict[str, Any]:
    """Regenerate prompt for a single scene, optionally with revision notes."""
    scenes = state.get("scenes", [])
    scene = next((s for s in scenes if s.get("scene_id") == scene_id), None)
    if not scene:
        raise ValueError(f"Scene {scene_id} not found")

    treatment_ctx = _treatment_context(creative_treatment)
    visual_style = creative_treatment.get("visual_style", "cinematic")

    if notes:
        treatment_ctx += f"\n\nREVISION NOTES: {notes}"

    # Same continuous-mode gate as generate_prompts
    if bool(config.get("continuous_video_mode", False)):
        sys_prompt = _PROMPT_WRITER_SYSTEM + "\n\n" + _CONTINUOUS_MODE_ADDENDUM
    else:
        sys_prompt = _PROMPT_WRITER_SYSTEM

    # Film school RAG
    from .film_knowledge.rag import retrieve_film_context, build_scene_query
    film_ctx = retrieve_film_context(build_scene_query(scene), top_k=3)
    if film_ctx:
        sys_prompt = sys_prompt + "\n\n" + film_ctx

    prompt = _generate_single(scene, treatment_ctx, visual_style,
                               system_prompt=sys_prompt)
    scene["prompt"] = prompt
    scene["prompt_text"] = prompt.get("prompt_text", "")
    _save_scene_files(state, scene)

    pm.save_state(state)
    return prompt


# ---------------------------------------------------------------------------
# Internal generation
# ---------------------------------------------------------------------------

def _treatment_context(treatment: Dict[str, Any]) -> str:
    """Build treatment context string for prompt generation."""
    parts = [
        f"Visual style: {treatment.get('visual_style', 'cinematic')}",
        f"Treatment type: {treatment.get('treatment_type', 'montage')}",
        f"Camera style: {treatment.get('camera_style', 'varied')}",
        f"Shot aggression: {treatment.get('shot_aggression', 'moderate')}",
        f"Transition intensity: {treatment.get('transition_intensity', 'moderate')}",
    ]
    # Subject/character – critical for keeping the main subject in every scene
    subjects = treatment.get("subject_suggestions", [])
    if subjects:
        parts.append(f"MAIN SUBJECT(S): {', '.join(subjects)}")
        parts.append("IMPORTANT: The main subject(s) listed above MUST appear in every scene's prompt_text.")
    motifs = treatment.get("motifs", [])
    if motifs:
        parts.append(f"Recurring motifs: {', '.join(motifs)}")
    palette = treatment.get("color_palette", [])
    if palette:
        parts.append(f"Color palette: {', '.join(palette)}")
    pacing = treatment.get("pacing_philosophy")
    if pacing:
        parts.append(f"Pacing: {pacing}")
    visual_evo = treatment.get("visual_evolution")
    if visual_evo:
        parts.append(f"Visual evolution: {visual_evo}")
    mood_arc = treatment.get("mood_arc")
    if mood_arc:
        parts.append(f"Mood arc: {mood_arc}")
    do_not = treatment.get("do_not", [])
    if do_not:
        parts.append(f"AVOID: {', '.join(do_not)}")
    return "\n".join(parts)


def _scene_context(scene: Dict[str, Any]) -> str:
    """Build context string for a single scene."""
    parts = [
        f"Scene: {scene.get('scene_id', '?')}",
        f"Time: {scene.get('start', 0):.1f}s – {scene.get('end', 0):.1f}s "
        f"(duration: {scene.get('duration', 0):.1f}s)",
        f"Section: {scene.get('section', '?')}",
        f"Energy: {scene.get('energy', 'medium')}",
        f"Purpose: {scene.get('purpose', '')}",
        f"Motion intensity: {scene.get('recommended_motion_intensity', 'medium')}",
        f"Visual density: {scene.get('recommended_visual_density', 'moderate')}",
        f"Cut rate: {scene.get('cut_rate', 'moderate')}",
    ]
    if scene.get("lyric_anchor"):
        parts.append(f"Lyric anchor: {scene['lyric_anchor']}")
    if scene.get("motif_hint"):
        parts.append(f"Motif hint: {scene['motif_hint']}")
    if scene.get("key_moment"):
        parts.append(f"KEY MOMENT: {scene['key_moment']}")
    if scene.get("pacing_notes"):
        parts.append(f"Pacing: {scene['pacing_notes']}")

    # In continuous mode the scene is a 20–30s continuous shot rather than
    # a single frame moment. Tell the LLM so it writes a motion sequence
    # for THIS scene in particular (the addendum covers the global rules;
    # this line spells out the exact duration to choreograph).
    if bool(config.get("continuous_video_mode", False)):
        dur = scene.get("duration", 0)
        parts.append(
            f"DURATION MODE: continuous shot sequence — this scene is "
            f"{dur:.1f}s of unbroken motion. Choreograph a sequence of "
            f"beats (internal cuts / angle pivots / action changes) "
            f"inside prompt_text that fills the full {dur:.1f}s. Subject, "
            f"style, palette, and lighting stay constant across the beats."
        )
    return "\n".join(parts)


def _extract_scene_list(data: Any) -> List[Dict[str, Any]] | None:
    """
    Normalize any LLM response shape into a flat list of scene prompt dicts.
    Handles: bare list, {"scenes": [...]}, {"scene_001": {...}, ...},
    nested wrappers, etc.
    """
    if isinstance(data, list):
        # Already a list — filter to dicts only
        return [x for x in data if isinstance(x, dict)]

    if not isinstance(data, dict):
        return None

    # Single scene dict (has scene_id or prompt_text at top level)
    if any(k in data for k in ("scene_id", "prompt_text", "subject")):
        return [data]

    # Try to find a list of scene dicts anywhere in the values
    for v in data.values():
        if isinstance(v, list) and v and isinstance(v[0], dict):
            return v

    # Maybe each value IS a scene dict (keyed by scene_id or number)
    vals = list(data.values())
    if vals and all(isinstance(v, dict) for v in vals):
        return vals

    # Recursively check one level deeper
    for v in data.values():
        if isinstance(v, dict):
            for vv in v.values():
                if isinstance(vv, list) and vv and isinstance(vv[0], dict):
                    return vv

    return None


def _generate_batch(
    scenes: List[Dict[str, Any]],
    treatment_ctx: str,
    visual_style: str,
    system_prompt: str | None = None,
) -> List[Dict[str, Any]] | None:
    """Generate prompts for a batch of scenes via LLM."""
    scene_descs = []
    for scene in scenes:
        scene_descs.append(_scene_context(scene))

    batch_text = "\n\n---\n\n".join(scene_descs)
    prompt = (
        f"CREATIVE TREATMENT:\n{treatment_ctx}\n\n"
        f"Generate prompts for these {len(scenes)} scenes:\n\n{batch_text}"
    )

    try:
        response = llm.chat_quick(
            prompt,
            system=system_prompt or _BATCH_PROMPT_SYSTEM,
            temperature=0.7,
            json_mode=True,
        )
        parsed = llm.parse_json_from_llm(response)
        log.info("Batch raw parsed type=%s keys=%s",
                  type(parsed).__name__,
                  list(parsed.keys())[:10] if isinstance(parsed, dict) else
                  len(parsed) if isinstance(parsed, list) else "N/A")
        result = _extract_scene_list(parsed)

        if isinstance(result, list) and len(result) >= 1:
            if len(result) != len(scenes):
                log.warning("Batch returned %d prompts for %d scenes – using what we got",
                            len(result), len(scenes))
            return result
        # Log what we actually got so we can diagnose
        log.warning("Batch returned no usable scene prompts (parsed type=%s, first 300 chars=%s)",
                    type(parsed).__name__, str(parsed)[:300])
        return None
    except Exception as exc:
        log.warning("Batch prompt generation failed: %s", exc)
        return None


def _generate_single(
    scene: Dict[str, Any],
    treatment_ctx: str,
    visual_style: str,
    subject_suggestions: List[str] | None = None,
    system_prompt: str | None = None,
) -> Dict[str, Any]:
    """Generate prompt for a single scene via LLM."""
    ctx = _scene_context(scene)
    prompt = (
        f"CREATIVE TREATMENT:\n{treatment_ctx}\n\n"
        f"Generate a visual prompt for this scene:\n\n{ctx}"
    )

    try:
        response = llm.chat_quick(
            prompt,
            system=system_prompt or _PROMPT_WRITER_SYSTEM,
            temperature=0.7,
            max_tokens=2048,
            json_mode=True,
        )
        result = llm.parse_json_from_llm(response)
        if isinstance(result, dict) and "prompt_text" in result:
            result["scene_id"] = scene.get("scene_id")
            return result
    except Exception as exc:
        log.warning("Single prompt generation failed for %s: %s",
                    scene.get("scene_id"), exc)

    # Heuristic fallback
    return _heuristic_prompt(scene, visual_style, [], subject_suggestions)


def _heuristic_prompt(
    scene: Dict[str, Any],
    visual_style: str,
    motifs: List[str],
    subject_suggestions: List[str] | None = None,
) -> Dict[str, Any]:
    """Build a basic prompt without LLM."""
    section = scene.get("section", "verse")
    energy = scene.get("energy", "medium")
    motion = scene.get("recommended_motion_intensity", "medium")

    # Use subject from treatment if available
    if subject_suggestions:
        subject = ", ".join(subject_suggestions)
    elif section == "chorus":
        subject = "bold dramatic imagery"
    elif section == "bridge":
        subject = "abstract shifting forms"
    elif section == "intro":
        subject = "an emerging landscape"
    elif section == "outro":
        subject = "fading light and space"
    else:
        subject = "a solitary figure"

    environment = "atmospheric environment with depth"
    if "dark" in visual_style.lower():
        environment = "shadowy industrial space"
    elif "dream" in visual_style.lower():
        environment = "ethereal otherworldly space"

    prompt_text = (
        f"{subject} in {environment}. "
        f"Visual style: {visual_style}. "
        f"Camera: {'dynamic tracking' if energy == 'high' else 'slow pan' if energy == 'low' else 'steady medium shot'}. "
        f"Motion: {motion}. "
        f"Mood: {scene.get('purpose', 'atmospheric')}."
    )

    return {
        "scene_id": scene.get("scene_id"),
        "subject": subject,
        "action": "present in the scene",
        "background_event": "atmospheric movement",
        "camera": "steady" if energy == "low" else "tracking",
        "framing": "wide" if section in ("intro", "outro") else "medium",
        "tone": scene.get("energy", "medium"),
        "environment": environment,
        "scene_role": scene.get("purpose", "continue visual flow"),
        "lighting": "dramatic side-lighting",
        "color_dominant": "desaturated",
        "motion_intensity": motion,
        "transition_hint": "cut",
        "prompt_text": prompt_text,
    }


# ---------------------------------------------------------------------------
# File I/O
# ---------------------------------------------------------------------------

def _save_scene_files(state: Dict[str, Any], scene: Dict[str, Any]) -> None:
    """Save scene prompt and metadata to the scene directory."""
    sid = scene.get("scene_id", "scene_000")
    d = pm.scene_dir(state, sid)

    # Save structured metadata
    meta_path = d / "scene_meta.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(scene, f, indent=2, default=str)

    # Save plain-text prompt
    prompt_path = d / "prompt.txt"
    prompt_text = scene.get("prompt_text", scene.get("prompt", {}).get("prompt_text", ""))
    prompt_path.write_text(prompt_text, encoding="utf-8")

    log.debug("Saved scene files for %s", sid)
