"""
Creative Director – autonomous music video treatment generator.

Combines audio analysis, lyric analysis, and user guidance to produce a
structured creative plan.  Capable of operating in blank-prompt mode
where it makes all creative decisions from audio/lyric signals alone.

Output: analysis/creative_treatment.json
"""

from __future__ import annotations

import json
import logging
from typing import Any, Dict, List, Optional

from . import config
from . import project_manager as pm
from . import llm_backend as llm

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Treatment types (not hardcoded clichés – expandable)
# ---------------------------------------------------------------------------
TREATMENT_TYPES = [
    "symbolic_emotional_montage",
    "performance_based",
    "loose_narrative",
    "dream_logic_surrealism",
    "abstract_visual_rhythm_collage",
    "dark_cinematic_realism",
    "romantic_memory_montage",
    "nature_metaphor_journey",
    "urban_isolation_portrait",
    "retro_analog_nostalgia",
    "sci_fi_digital_dreamscape",
    "documentary_intimacy",
    "animated_hybrid",
    "single_take_progression",
    "split_reality_contrast",
]

# ---------------------------------------------------------------------------
# System prompts
# ---------------------------------------------------------------------------

_DIRECTOR_SYSTEM = """\
You are an autonomous music video director.  Your job is to combine audio
analysis data, optional lyric analysis, and optional user creative guidance
into a single coherent creative treatment for a music video.

You must make decisive creative choices.  Do not hedge or list alternatives
unless you are ranking multiple treatments.

Your treatment must include ALL of the following fields as valid JSON:

{
  "treatment_name": "short evocative title for this treatment",
  "treatment_type": "one of the known types or a new one you invent",
  "visual_style": "detailed description of the visual look and feel",
  "color_palette": ["color1", "color2", "color3"],
  "pacing_philosophy": "how cuts and motion relate to the music",
  "motifs": ["recurring visual element 1", "element 2", ...],
  "subject_suggestions": ["who or what appears on screen"],
  "narrative_vs_symbolic_balance": "description of the balance",
  "camera_style": "camera movement tendencies and shot preferences",
  "shot_aggression": "calm|moderate|aggressive|mixed",
  "transition_intensity": "minimal|moderate|dynamic|chaotic",
  "visual_evolution": "how the visuals change from start to end",
  "mood_arc": "emotional journey from beginning to end",
  "key_visual_moments": [
    {"time_hint": "chorus", "visual": "description of peak visual moment"},
    ...
  ],
  "references": ["film, artist, or aesthetic reference 1", ...],
  "do_not": ["things to avoid in this video"]
}

Be specific and visually directive.  This plan will drive scene-level
prompt generation, so vague language is useless.
"""

_MULTI_TREATMENT_SYSTEM = """\
You are a music video creative director brainstorming multiple possible
treatments for a song.  Generate exactly 3 distinct creative treatment
concepts.  Each should be a different visual philosophy — do not give
three variations of the same idea.

Return a JSON array of 3 objects, each with these fields:
{
  "treatment_name": "short title",
  "treatment_type": "type name",
  "visual_style": "1-2 sentence visual description",
  "mood_match_score": 0.0-1.0,
  "energy_match_score": 0.0-1.0,
  "originality_score": 0.0-1.0,
  "brief_adherence_score": 0.0-1.0,
  "brief_rationale": "why this treatment fits this song"
}

In blank/guided mode there is no fixed brief, so set brief_adherence_score
to 1.0 for every candidate.
"""

# In DIRECTED mode the user has given an explicit creative brief. The job is
# NOT to invent fresh art-school concepts — it is to propose ways to EXECUTE
# the user's stated vision faithfully. Divergence from the brief is failure.
_MULTI_TREATMENT_SYSTEM_DIRECTED = """\
You are a music video director executing a CLIENT BRIEF. The context contains
a "USER CREATIVE DIRECTION" section — that brief is AUTHORITATIVE and
overrides any instinct you derive from the audio/tempo analysis.

Your job is to propose exactly 3 ways to EXECUTE the user's stated vision —
NOT 3 different visual philosophies. All three candidates share the user's
core concept, subjects, tone, energy, setting, and narrative events. They
differ ONLY in execution nuance: shot selection, framing emphasis, comedic
or dramatic timing, color-grade flavor, edit rhythm details.

ABSOLUTE RULES:
- Every candidate MUST faithfully realize the user's brief. Same characters
  (with their described traits), same setting, same tone, same energy level,
  same narrative events.
- DO NOT substitute your own artistic philosophy for the user's. If the user
  asked for fast-cutting, over-the-top comedy, ALL three candidates are
  fast-cutting, over-the-top comedy.
- If the brief describes literal events ("he makes phone calls", "angry
  people scream", "a bro-hug"), this is a NARRATIVE video — depict those
  events literally. Do NOT abstract them into symbolism, frozen tableaux, or
  slow-cinema portraiture.
- NEVER use the song's tempo/BPM or "low energy" as a reason to override the
  brief's stated pacing. The user's stated energy wins over the audio.
- brief_adherence_score (0.0-1.0): how faithfully this candidate realizes the
  user's brief. All three should score high; a low score means you drifted.

Return a JSON array of 3 objects, each with these fields:
{
  "treatment_name": "short title",
  "treatment_type": "type name (use 'loose_narrative' or 'single_take_progression' for story-driven briefs)",
  "visual_style": "1-2 sentence visual description that matches the brief",
  "mood_match_score": 0.0-1.0,
  "energy_match_score": 0.0-1.0,
  "originality_score": 0.0-1.0,
  "brief_adherence_score": 0.0-1.0,
  "brief_rationale": "how this candidate realizes the user's brief"
}
"""

# Appended to _DIRECTOR_SYSTEM during expansion when mode == directed.
_DIRECTOR_DIRECTED_ADDENDUM = """\

DIRECTED MODE — THE USER BRIEF IS LAW.
The context contains a "USER CREATIVE DIRECTION" section. That brief is
authoritative and overrides any audio/lyric-derived instinct.

- Realize the user's subjects, setting, tone, energy, pacing, and narrative
  events EXACTLY as described. Do not reinterpret or "elevate" them.
- If the brief describes specific actions/events, this is a NARRATIVE video.
  "Show, don't tell" means SHOW the action — characters actively DOING things
  (gesturing, laughing, shouting, hugging, dancing) — NOT static portraits of
  someone facing the camera. Every subject_suggestion must be a character
  caught mid-action, never just posing.
- shot_aggression, transition_intensity, and pacing_philosophy MUST match the
  brief's stated energy (e.g. "fast-cutting, over-the-top" => aggressive shot
  aggression + dynamic/chaotic transitions + fast cutting), NOT the song's BPM.
- key_visual_moments must depict the literal story beats the user described,
  mapped onto the song's sections in narrative order.
- CRITICAL: the "do_not" field must NEVER contain anything the user explicitly
  asked for. Putting a user-requested element (the comedy, the beer, the phone
  calls, the golden-hour look, the fast cuts) into "do_not" is a hard failure.
  "do_not" is ONLY for things that would BREAK the user's stated vision.
"""


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def generate_treatment(
    state: Dict[str, Any],
    audio_analysis: Dict[str, Any],
    lyrics_analysis: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Generate a creative treatment plan for the music video.

    In blank-prompt mode, derives everything from audio + lyrics.
    In guided mode, obeys style guidance.
    In directed mode, uses user prompt as primary creative input.

    Returns the treatment dict and saves to disk.
    """
    mode = state.get("mode", "blank")
    user_prompt = state.get("user_prompt")
    style_guidance = state.get("style_guidance")

    log.info("Generating creative treatment (mode=%s)", mode)

    # ---- Build context for LLM ----
    context = _build_context(audio_analysis, lyrics_analysis, user_prompt, style_guidance, mode)

    # ---- Step 1: Generate multiple candidate treatments ----
    candidates = _generate_candidates(context, audio_analysis, mode)

    # ---- Step 2: Select best treatment ----
    selected = _select_best(candidates, audio_analysis, mode)
    log.info("Selected treatment: %s (%s)", selected.get("treatment_name"), selected.get("treatment_type"))

    # ---- Step 3: Expand into full treatment ----
    treatment = _expand_treatment(selected, context, audio_analysis, lyrics_analysis, mode)

    # ---- Add metadata ----
    treatment["mode"] = mode
    treatment["candidates_considered"] = len(candidates)
    treatment["all_candidates"] = candidates

    pm.save_analysis(state, "creative_treatment.json", treatment)
    log.info("Creative treatment saved")
    return treatment


# ---------------------------------------------------------------------------
# Internal
# ---------------------------------------------------------------------------

def _build_context(
    audio: Dict[str, Any],
    lyrics: Optional[Dict[str, Any]],
    user_prompt: Optional[str],
    style_guidance: Optional[str],
    mode: str,
) -> str:
    """Build the context string for LLM prompts."""
    parts = []

    # Audio summary
    parts.append("=== AUDIO ANALYSIS ===")
    parts.append(f"Duration: {audio['duration_seconds']}s")
    parts.append(f"BPM: {audio['bpm']}")
    parts.append(f"Tempo stability: {audio.get('tempo_stability', 'unknown')}")
    parts.append(f"Mood descriptors: {', '.join(audio.get('mood_descriptors', []))}")

    sections = audio.get("sections", [])
    if sections:
        parts.append(f"Song structure ({len(sections)} sections):")
        for s in sections:
            parts.append(f"  {s['label']}: {s['start']:.1f}s – {s['end']:.1f}s "
                        f"(energy: {s['avg_energy']:.2f})")

    cuts = audio.get("section_cut_rates", [])
    if cuts:
        parts.append("Suggested pacing:")
        for c in cuts:
            parts.append(f"  {c['section_label']}: cuts={c['cut_rate']}, "
                        f"energy={c['shot_energy']}, density={c['visual_density']}")

    peaks = audio.get("dynamic_peaks", [])
    if peaks:
        peak_strs = [f"{p['time']:.0f}s" for p in peaks[:10]]
        parts.append(f"Dynamic peaks at: {', '.join(peak_strs)}")

    quiet = audio.get("quiet_sections", [])
    if quiet:
        parts.append(f"Quiet sections: {len(quiet)} found")

    # Lyrics summary
    if lyrics:
        parts.append("\n=== LYRICS ANALYSIS ===")
        parts.append(f"Lines: {lyrics.get('total_lines', 0)}")
        parts.append(f"Emotional content: {', '.join(lyrics.get('emotional_content', []))}")
        parts.append(f"Imagery words: {', '.join(lyrics.get('imagery_words', [])[:15])}")
        parts.append(f"Motifs: {', '.join(m['word'] for m in lyrics.get('recurring_motifs', [])[:10])}")
        parts.append(f"Settings: {', '.join(lyrics.get('settings_words', [])[:10])}")

        interp = lyrics.get("interpretation_suggestions", [])
        if interp:
            parts.append("Interpretation suggestions:")
            for s in interp:
                parts.append(f"  {s['mode']}: {s['description']} ({s['confidence']})")

        enrichment = lyrics.get("llm_enrichment")
        if enrichment:
            parts.append(f"Symbolic concepts: {', '.join(enrichment.get('symbolic_concepts', []))}")
            parts.append(f"Recommended: {enrichment.get('recommended_treatment', 'N/A')}")

    # User direction
    if mode == "directed" and user_prompt:
        parts.append(f"\n=== USER CREATIVE DIRECTION ===\n{user_prompt}")
    elif mode == "guided" and style_guidance:
        parts.append(f"\n=== STYLE GUIDANCE ===\n{style_guidance}")
    elif mode == "blank":
        parts.append("\n=== MODE: BLANK PROMPT ===")
        parts.append("No user direction provided. You must make ALL creative decisions "
                     "based on audio and lyric analysis alone. Be bold and specific.")

    return "\n".join(parts)


def _generate_candidates(
    context: str, audio: Dict[str, Any], mode: str = "blank",
) -> List[Dict[str, Any]]:
    """Generate multiple treatment candidates via LLM."""
    # Film school RAG: retrieve broad cinematography context for treatment design
    try:
        from .film_knowledge.rag import retrieve_film_context
        film_ctx = retrieve_film_context(
            "music video creative direction, visual style, narrative structure, "
            "shot design, pacing philosophy, color palette, motif design",
            top_k=5,
        )
    except Exception:
        film_ctx = ""
    # In directed mode, the user brief is law — use the fidelity-first system
    # prompt so all candidates EXECUTE the brief instead of inventing rival art.
    base_system = (
        _MULTI_TREATMENT_SYSTEM_DIRECTED if mode == "directed"
        else _MULTI_TREATMENT_SYSTEM
    )
    system = base_system + ("\n\n" + film_ctx if film_ctx else "")

    try:
        response = llm.chat_quick(
            f"Generate 3 distinct music video treatment concepts for this song:\n\n{context}",
            system=system,
            temperature=0.8,
            max_tokens=4096,
            json_mode=True,
        )
        candidates = llm.parse_json_from_llm(response)
        if isinstance(candidates, list) and len(candidates) >= 2:
            log.info("Generated %d treatment candidates", len(candidates))
            return candidates
    except Exception as exc:
        log.warning("LLM candidate generation failed: %s – using heuristic fallback", exc)

    # Heuristic fallback
    return _heuristic_candidates(audio)


def _heuristic_candidates(audio: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Generate treatment candidates without LLM."""
    moods = audio.get("mood_descriptors", [])
    bpm = audio.get("bpm", 120)
    energy = sum(p["value"] for p in audio.get("energy_curve", [{"value": 0.5}])) / max(1, len(audio.get("energy_curve", [1])))

    candidates = []

    # Candidate 1: energy-matched
    if energy > 0.6 and bpm > 120:
        candidates.append({
            "treatment_name": "Kinetic Energy Rush",
            "treatment_type": "abstract_visual_rhythm_collage",
            "visual_style": "Fast cuts, bold colours, high contrast motion",
            "mood_match_score": 0.8,
            "energy_match_score": 0.9,
            "originality_score": 0.5,
            "brief_rationale": "High energy song demands high-impact visuals",
        })
    else:
        candidates.append({
            "treatment_name": "Slow Burn Atmosphere",
            "treatment_type": "symbolic_emotional_montage",
            "visual_style": "Lingering shots, muted palette, atmospheric grain",
            "mood_match_score": 0.7,
            "energy_match_score": 0.8,
            "originality_score": 0.6,
            "brief_rationale": "Lower energy song benefits from contemplative pacing",
        })

    # Candidate 2: always offer performance
    candidates.append({
        "treatment_name": "Raw Performance",
        "treatment_type": "performance_based",
        "visual_style": "Single subject, dramatic lighting, intimate camera work",
        "mood_match_score": 0.6,
        "energy_match_score": 0.7,
        "originality_score": 0.4,
        "brief_rationale": "Performance-based video works for any song",
    })

    # Candidate 3: surreal option
    candidates.append({
        "treatment_name": "Dream State",
        "treatment_type": "dream_logic_surrealism",
        "visual_style": "Non-linear imagery, impossible spaces, fluid transitions",
        "mood_match_score": 0.5,
        "energy_match_score": 0.5,
        "originality_score": 0.9,
        "brief_rationale": "Surreal approach allows maximum visual freedom",
    })

    return candidates


def _select_best(
    candidates: List[Dict[str, Any]],
    audio: Dict[str, Any],
    mode: str,
) -> Dict[str, Any]:
    """Score and select the best treatment candidate."""
    if not candidates:
        return _heuristic_candidates(audio)[0]

    for c in candidates:
        mood = c.get("mood_match_score", 0.5)
        energy = c.get("energy_match_score", 0.5)
        orig = c.get("originality_score", 0.5)
        adherence = c.get("brief_adherence_score", 0.8)

        # Weight depends on mode
        if mode == "blank":
            # In blank mode, mood and energy match matter most
            c["_total_score"] = mood * 0.4 + energy * 0.4 + orig * 0.2
        elif mode == "guided":
            c["_total_score"] = mood * 0.5 + energy * 0.3 + orig * 0.2
        else:
            # Directed mode — the user has a vision, so FIDELITY to the brief
            # dominates. (Previously this weighted originality highest, which
            # picked the candidate that diverged MOST from the user's brief —
            # e.g. turning a fast-cut comedy into slow-cinema symbolism.)
            # Originality is deliberately excluded; we do not reward drift.
            c["_total_score"] = adherence * 0.7 + mood * 0.15 + energy * 0.15

    candidates.sort(key=lambda c: c.get("_total_score", 0), reverse=True)
    best = candidates[0]
    log.info("Best candidate: %s (score=%.2f)", best.get("treatment_name"), best.get("_total_score", 0))
    return best


def _expand_treatment(
    selected: Dict[str, Any],
    context: str,
    audio: Dict[str, Any],
    lyrics: Optional[Dict[str, Any]],
    mode: str = "blank",
) -> Dict[str, Any]:
    """Expand a brief candidate into a full treatment plan via LLM."""
    prompt = (
        f"Expand this music video treatment concept into a full creative plan.\n\n"
        f"Selected concept:\n"
        f"  Name: {selected.get('treatment_name')}\n"
        f"  Type: {selected.get('treatment_type')}\n"
        f"  Style: {selected.get('visual_style')}\n"
        f"  Rationale: {selected.get('brief_rationale')}\n\n"
        f"Song context:\n{context}\n\n"
        f"Generate the FULL treatment plan with all required fields."
    )

    # Film school RAG: targeted retrieval based on the selected treatment style
    try:
        from .film_knowledge.rag import retrieve_film_context
        film_ctx = retrieve_film_context(
            f"music video treatment, visual style: {selected.get('visual_style', '')}, "
            f"type: {selected.get('treatment_type', '')}, "
            f"pacing, color palette, shot design, motif",
            top_k=5,
        )
    except Exception:
        film_ctx = ""
    director_sys = _DIRECTOR_SYSTEM
    if mode == "directed":
        director_sys += _DIRECTOR_DIRECTED_ADDENDUM
    director_sys += ("\n\n" + film_ctx if film_ctx else "")

    try:
        response = llm.chat_quick(
            prompt,
            system=director_sys,
            temperature=0.7,
            max_tokens=8192,
            json_mode=True,
        )
        treatment = llm.parse_json_from_llm(response)
        if isinstance(treatment, dict) and "treatment_name" in treatment:
            return treatment
    except Exception as exc:
        log.warning("LLM treatment expansion failed: %s – using heuristic", exc)

    # Heuristic expansion
    return _heuristic_expand(selected, audio, lyrics)


def _heuristic_expand(
    selected: Dict[str, Any],
    audio: Dict[str, Any],
    lyrics: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    """Build a full treatment without LLM."""
    moods = audio.get("mood_descriptors", ["atmospheric"])
    sections = audio.get("sections", [])

    return {
        "treatment_name": selected.get("treatment_name", "Untitled Treatment"),
        "treatment_type": selected.get("treatment_type", "symbolic_emotional_montage"),
        "visual_style": selected.get("visual_style", "cinematic, atmospheric, film-grain"),
        "color_palette": ["deep blue", "amber", "shadow black"],
        "pacing_philosophy": (
            "Cuts follow the beat in high-energy sections, "
            "linger during quiet passages, build gradually through verses"
        ),
        "motifs": (
            [m["word"] for m in (lyrics or {}).get("recurring_motifs", [])[:5]]
            or ["light and shadow contrast", "movement through space"]
        ),
        "subject_suggestions": ["solo figure", "environmental details", "abstract textures"],
        "narrative_vs_symbolic_balance": "predominantly symbolic with moments of narrative clarity",
        "camera_style": "slow tracking with occasional handheld urgency during peaks",
        "shot_aggression": "moderate",
        "transition_intensity": "moderate",
        "visual_evolution": (
            f"Opens minimal during intro, builds density through "
            f"{len([s for s in sections if s['label'] == 'verse'])} verse sections, "
            f"peaks at chorus, strips back for bridge, resolves in outro"
        ),
        "mood_arc": f"Journey from {moods[0] if moods else 'calm'} to peak intensity and resolution",
        "key_visual_moments": [
            {"time_hint": "first chorus", "visual": "visual intensity peak with rapid montage"},
            {"time_hint": "bridge", "visual": "stripped back, single subject, intimate"},
            {"time_hint": "final chorus", "visual": "maximum visual density and scale"},
        ],
        "references": ["Wong Kar-wai colour work", "Tarsem Singh surrealism"],
        "do_not": [
            "cliché lip-sync performance",
            "literal illustration of every lyric line",
            "jump cuts without musical motivation",
        ],
    }
