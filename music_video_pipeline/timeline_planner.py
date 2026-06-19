"""
Timeline Planner – converts audio analysis + creative treatment into a
precise sequence of timed scenes.

This is one of the most critical stages.  Every scene gets explicit start,
duration, and end times derived from the song structure.  Sequential timing
logic ensures scene N+1 starts exactly where scene N ends.

Output: analysis/timeline_plan.json  +  populates state["scenes"]
"""

from __future__ import annotations

import json
import logging
import math
from typing import Any, Dict, List, Optional

from . import config
from . import project_manager as pm
from . import llm_backend as llm

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def plan_timeline(
    state: Dict[str, Any],
    audio_analysis: Dict[str, Any],
    creative_treatment: Dict[str, Any],
    lyrics_analysis: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """
    Generate a full scene timeline from the song analysis and creative treatment.

    Returns the scene list and saves to analysis/timeline_plan.json.
    Also populates state["scenes"] and state["total_scenes"].
    """
    duration = audio_analysis["duration_seconds"]
    sections = audio_analysis.get("sections", [])
    cut_rates = audio_analysis.get("section_cut_rates", [])
    bpm = audio_analysis.get("bpm", 120)
    treatment = creative_treatment

    beats = audio_analysis.get("beat_times", [])

    # Extract lyric segment timestamps if available (from Whisper transcription)
    lyric_segments = None
    if lyrics_analysis:
        lyric_segments = lyrics_analysis.get("whisper_segments",
                         lyrics_analysis.get("timed_segments", []))

    # ----------------------------------------------------------------------
    # Duration targets — in continuous_video_mode we deliberately force long
    # 20–30s scenes so that a) the one keyframe chain has fewer anchor points
    # (less subject drift between resyncs) and b) each LTX call is a long
    # coherent shot sequence. The LLM gets a matching instruction in
    # scene_prompt_gen to describe motion/internal cuts within each scene.
    # ----------------------------------------------------------------------
    continuous = bool(config.get("continuous_video_mode", False))
    if continuous:
        min_dur = 20.0
        max_dur = 30.0
        sweet_spot = 25.0
        log.info("===== continuous_video_mode ON =====")
        log.info("Scene durations forced to 20-30s (target 25s) — fewer, "
                 "longer continuous shots to minimise drift across the chain.")
    else:
        min_dur = config.get("min_scene_duration", 2.0)
        max_dur = config.get("max_scene_duration", 30.0)
        sweet_spot = config.get("scene_duration_sweet_spot", 10.0)

    log.info("Planning timeline for %.1fs song (%d sections) — target %.1fs/scene",
             duration, len(sections), sweet_spot)

    # Step 1: Determine scene boundaries from sections
    raw_scenes = _section_to_scenes(
        sections, cut_rates, duration, bpm, beats, lyric_segments,
        min_dur=min_dur, max_dur=max_dur, sweet_spot=sweet_spot,
    )

    # Ensure minimum scene count.
    #   default    — at least 1 scene per ~8 seconds (keeps montages dense)
    #   continuous — at least 1 scene per ~25 seconds (the whole point is fewer, longer scenes)
    if continuous:
        min_scenes = max(1, int(duration / sweet_spot))
    else:
        min_scenes = max(3, int(duration / 8))
    if len(raw_scenes) < min_scenes:
        log.info("Only %d scenes from sections — subdividing to reach minimum %d",
                 len(raw_scenes), min_scenes)
        raw_scenes = _subdivide_to_minimum(raw_scenes, min_scenes, bpm, beats)

    # Step 2: Ensure sequential timing
    scenes = _enforce_sequential_timing(raw_scenes, duration)

    # Step 3: Snap durations to LTX-compatible frame counts
    fps = config.get("target_fps", 24)
    scenes = _snap_to_ltx_durations(scenes, fps)
    # Re-enforce sequential timing after snapping (starts/ends shift)
    scenes = _enforce_sequential_timing(scenes, duration)

    log.info("Durations snapped to LTX grid (8n+1 frames @ %dfps, step=%.3fs)",
             fps, 8.0 / fps)

    # Step 4: Enrich with creative direction
    scenes = _enrich_scenes(scenes, treatment, audio_analysis, lyrics_analysis)

    # Step 5: Add scene IDs and metadata
    for i, scene in enumerate(scenes):
        scene["scene_id"] = f"scene_{i + 1:03d}"
        scene["scene_number"] = i + 1
        scene["target_duration"] = scene["duration"]
        scene["actual_duration"] = None  # filled by ia2v / assembly
        scene["status"] = "planned"

    # Save
    timeline_data = {
        "song_duration": duration,
        "total_scenes": len(scenes),
        "bpm": bpm,
        "scenes": scenes,
    }
    pm.save_analysis(state, "timeline_plan.json", timeline_data)

    # Update state
    state["scenes"] = scenes
    state["total_scenes"] = len(scenes)
    pm.save_state(state)
    pm.ensure_scene_dirs(state)

    log.info("Timeline planned: %d scenes covering %.1fs", len(scenes), duration)
    return scenes


# ---------------------------------------------------------------------------
# Scene boundary generation
# ---------------------------------------------------------------------------

def _section_to_scenes(
    sections: List[Dict[str, Any]],
    cut_rates: List[Dict[str, Any]],
    total_duration: float,
    bpm: float,
    beats: List[float] | None = None,
    lyric_segments: List[Dict[str, Any]] | None = None,
    *,
    min_dur: float | None = None,
    max_dur: float | None = None,
    sweet_spot: float | None = None,
) -> List[Dict[str, Any]]:
    """
    Convert song sections into scenes.  Long sections are subdivided based
    on suggested cut rate, energy, BPM, and lyric timestamps.

    Cut points snap to the nearest beat boundary when beat data is available.
    Lyric segment boundaries are used as preferred cut points when present.

    ``min_dur`` / ``max_dur`` / ``sweet_spot`` are passed in by the caller so
    continuous_video_mode can override the default config-driven values.
    When any is left as ``None``, the config default is used.
    """
    if min_dur is None:
        min_dur = config.get("min_scene_duration", 2.0)
    if max_dur is None:
        max_dur = config.get("max_scene_duration", 30.0)
    if sweet_spot is None:
        sweet_spot = config.get("scene_duration_sweet_spot", 10.0)

    # Beat period for snapping
    beat_period = 60.0 / bpm if bpm > 0 else 0.5
    # Use bar boundaries (4 beats) as natural cut points
    bar_period = beat_period * 4

    scenes: List[Dict[str, Any]] = []

    # Build cut-rate lookup
    cut_lookup = {}
    for cr in cut_rates:
        cut_lookup[cr["section_label"]] = cr

    # Build lyric boundary candidates (start times of lyric segments)
    lyric_cuts: List[float] = []
    if lyric_segments:
        for seg in lyric_segments:
            t = seg.get("start", seg.get("time"))
            if t is not None:
                lyric_cuts.append(float(t))
        lyric_cuts.sort()

    for sec in sections:
        sec_start = sec["start"]
        sec_end = sec["end"]
        sec_dur = sec["duration"]
        label = sec["label"]
        energy = sec["avg_energy"]
        cr = cut_lookup.get(label, {})

        # Determine target scene duration for this section
        if cr.get("cut_rate") == "fast":
            target = max(min_dur, sweet_spot * 0.5)
        elif cr.get("cut_rate") == "slow":
            target = min(max_dur, sweet_spot * 1.2)
        else:
            target = sweet_spot

        # Subdivide if section is longer than target
        if sec_dur <= target * 1.3:
            # Single scene for this section
            scenes.append({
                "start": sec_start,
                "duration": sec_dur,
                "end": sec_end,
                "section": label,
                "section_index": sec.get("section_index", 0),
                "energy": _energy_label(energy),
                "energy_value": energy,
            })
        else:
            # Find cut points within this section
            cut_points = _find_cut_points(
                sec_start, sec_end, target, min_dur, max_dur,
                bar_period, beats, lyric_cuts,
            )

            prev = sec_start
            for cp in cut_points:
                scenes.append({
                    "start": round(prev, 2),
                    "duration": round(cp - prev, 2),
                    "end": round(cp, 2),
                    "section": label,
                    "section_index": sec.get("section_index", 0),
                    "energy": _energy_label(energy),
                    "energy_value": energy,
                })
                prev = cp
            # Final sub-scene to section end
            if prev < sec_end - 0.1:
                scenes.append({
                    "start": round(prev, 2),
                    "duration": round(sec_end - prev, 2),
                    "end": round(sec_end, 2),
                    "section": label,
                    "section_index": sec.get("section_index", 0),
                    "energy": _energy_label(energy),
                    "energy_value": energy,
                })

    return scenes


def _find_cut_points(
    start: float, end: float, target: float,
    min_dur: float, max_dur: float,
    bar_period: float,
    beats: List[float] | None,
    lyric_cuts: List[float],
) -> List[float]:
    """
    Find optimal cut points within a section, preferring:
      1. Lyric segment boundaries (verse/line starts)
      2. Beat/bar boundaries
      3. Evenly spaced fallback

    Returns sorted list of cut times (not including start or end).
    """
    sec_dur = end - start
    n_cuts = max(1, round(sec_dur / target) - 1)

    # Candidate cut points: lyric boundaries within this section
    candidates = [t for t in lyric_cuts if start + min_dur < t < end - min_dur]

    # Add bar-aligned candidates if we have beats
    if beats:
        bar_beats = [b for b in beats if start + min_dur < b < end - min_dur]
        # Filter to roughly bar boundaries (every ~4 beats)
        if bar_beats:
            candidates.extend(bar_beats[::4])
    elif bar_period > 0:
        # Generate bar-aligned points from BPM
        t = start + bar_period
        while t < end - min_dur:
            candidates.append(t)
            t += bar_period

    candidates = sorted(set(candidates))

    if not candidates:
        # Evenly spaced fallback
        return [round(start + (i + 1) * sec_dur / (n_cuts + 1), 2) for i in range(n_cuts)]

    # Greedily select n_cuts candidates closest to ideal evenly-spaced positions
    ideal_positions = [start + (i + 1) * sec_dur / (n_cuts + 1) for i in range(n_cuts)]
    selected = []
    used = set()
    for ideal in ideal_positions:
        best = None
        best_dist = float("inf")
        for j, c in enumerate(candidates):
            if j in used:
                continue
            dist = abs(c - ideal)
            if dist < best_dist:
                best_dist = dist
                best = j
        if best is not None and best_dist < target * 0.5:
            selected.append(candidates[best])
            used.add(best)

    # Validate minimum durations between consecutive cuts
    selected.sort()
    validated = []
    prev = start
    for cp in selected:
        if cp - prev >= min_dur and end - cp >= min_dur:
            validated.append(cp)
            prev = cp

    return validated


def _enforce_sequential_timing(
    scenes: List[Dict[str, Any]], total_duration: float,
) -> List[Dict[str, Any]]:
    """
    Ensure strict sequential timing: scene N+1 starts at scene N end.
    Fix any gaps or overlaps.
    """
    if not scenes:
        return scenes

    # Sort by start time
    scenes.sort(key=lambda s: s["start"])

    # Enforce sequential
    cursor = 0.0
    for scene in scenes:
        scene["start"] = round(cursor, 3)
        scene["end"] = round(cursor + scene["duration"], 3)
        cursor = scene["end"]

    # Adjust last scene to cover remaining duration
    if scenes and scenes[-1]["end"] < total_duration:
        gap = total_duration - scenes[-1]["end"]
        if gap < 5.0:
            # Extend last scene
            scenes[-1]["duration"] = round(scenes[-1]["duration"] + gap, 3)
            scenes[-1]["end"] = round(total_duration, 3)
        else:
            # Add a final scene
            scenes.append({
                "start": scenes[-1]["end"],
                "duration": round(gap, 3),
                "end": round(total_duration, 3),
                "section": "outro",
                "section_index": scenes[-1].get("section_index", 0) + 1,
                "energy": "fading",
                "energy_value": 0.2,
            })
    elif scenes and scenes[-1]["end"] > total_duration + 0.5:
        # Trim last scene
        overshoot = scenes[-1]["end"] - total_duration
        scenes[-1]["duration"] = round(scenes[-1]["duration"] - overshoot, 3)
        scenes[-1]["end"] = round(total_duration, 3)

    return scenes


# ---------------------------------------------------------------------------
# Scene enrichment
# ---------------------------------------------------------------------------

def _enrich_scenes(
    scenes: List[Dict[str, Any]],
    treatment: Dict[str, Any],
    audio: Dict[str, Any],
    lyrics: Optional[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Add creative direction, pacing notes, and lyric anchors to each scene."""
    pacing = treatment.get("pacing_philosophy", "follow the music")
    motifs = treatment.get("motifs", [])
    visual_style = treatment.get("visual_style", "cinematic")
    shot_aggression = treatment.get("shot_aggression", "moderate")
    key_moments = treatment.get("key_visual_moments", [])

    # Build lyric line mapping if available
    lyric_lines = _build_lyric_timeline(lyrics, audio) if lyrics else {}

    for i, scene in enumerate(scenes):
        # Purpose
        scene["purpose"] = _scene_purpose(scene, i, len(scenes), treatment)

        # Cut rate / pacing
        energy = scene.get("energy_value", 0.5)
        scene["cut_rate"] = "fast" if energy > 0.7 else "slow" if energy < 0.3 else "moderate"

        # Visual density and motion
        scene["recommended_visual_density"] = (
            "dense" if energy > 0.6 else "sparse" if energy < 0.3 else "moderate"
        )
        scene["recommended_motion_intensity"] = (
            "high" if energy > 0.6 else "low" if energy < 0.3 else "medium"
        )

        # Pacing notes
        scene["pacing_notes"] = (
            f"{pacing}. Section: {scene['section']}. "
            f"Shot aggression: {shot_aggression}. Energy: {scene['energy']}."
        )

        # Lyric anchor
        scene["lyric_anchor"] = lyric_lines.get(i)

        # Motif hint (cycle through motifs)
        if motifs:
            scene["motif_hint"] = motifs[i % len(motifs)]

        # Prompt generation notes
        scene["prompt_notes"] = (
            f"Visual style: {visual_style}. "
            f"Motion: {scene['recommended_motion_intensity']}. "
            f"Density: {scene['recommended_visual_density']}."
        )

        # Check for key visual moments
        for km in key_moments:
            hint = km.get("time_hint", "").lower()
            if hint in scene.get("section", "").lower():
                scene["key_moment"] = km.get("visual")

    return scenes


def _scene_purpose(
    scene: Dict[str, Any], idx: int, total: int,
    treatment: Dict[str, Any],
) -> str:
    """Generate a purpose description for the scene."""
    section = scene.get("section", "")
    pos = idx / max(1, total - 1)

    if section == "intro":
        return "establish mood, introduce visual world"
    elif section == "outro":
        return "resolve visual journey, fade or conclude"
    elif section == "bridge":
        return "contrast or shift perspective, create visual breathing room"
    elif section == "chorus":
        return "peak visual intensity, deliver core imagery"
    elif section == "verse":
        if pos < 0.3:
            return "introduce subject and emotional context"
        return "develop visual narrative, build toward next peak"
    elif section == "breakdown":
        return "strip back visuals, create tension through restraint"
    else:
        return "continue visual flow, maintain engagement"


def _build_lyric_timeline(
    lyrics: Dict[str, Any], audio: Dict[str, Any],
) -> Dict[int, str]:
    """
    Rough mapping of lyric stanzas to scene indices.
    This is approximate – no forced alignment.
    """
    stanzas = lyrics.get("stanzas", [])
    if not stanzas:
        return {}

    sections = audio.get("sections", [])
    if not sections:
        return {}

    mapping = {}
    # Simple distribution: spread stanzas across non-intro/outro sections
    singable_sections = [s for s in sections if s["label"] not in ("intro", "outro")]
    if not singable_sections:
        singable_sections = sections

    stanza_idx = 0
    for i, sec in enumerate(singable_sections):
        if stanza_idx < len(stanzas):
            lines = stanzas[stanza_idx].get("lines", [])
            mapping[i] = " / ".join(lines[:2])  # first 2 lines as anchor
            stanza_idx += 1

    return mapping


def _subdivide_to_minimum(
    scenes: List[Dict[str, Any]], min_count: int,
    bpm: float, beats: List[float] | None,
) -> List[Dict[str, Any]]:
    """Subdivide the longest scenes until we reach min_count scenes."""
    result = list(scenes)
    while len(result) < min_count:
        # Find the longest scene
        longest_idx = max(range(len(result)), key=lambda i: result[i]["duration"])
        scene = result[longest_idx]
        dur = scene["duration"]

        if dur < 4.0:
            break  # can't subdivide further

        mid = scene["start"] + dur / 2

        # Snap to nearest beat if possible
        if beats:
            nearby = [b for b in beats if scene["start"] + 1.5 < b < scene["end"] - 1.5]
            if nearby:
                mid = min(nearby, key=lambda b: abs(b - mid))

        s1 = dict(scene, end=round(mid, 2), duration=round(mid - scene["start"], 2))
        s2 = dict(scene, start=round(mid, 2), duration=round(scene["end"] - mid, 2))

        result[longest_idx:longest_idx + 1] = [s1, s2]

    return result


def _snap_to_ltx_durations(
    scenes: List[Dict[str, Any]],
    fps: int = 24,
) -> List[Dict[str, Any]]:
    """
    Snap each scene's duration to the nearest LTX-compatible value.

    LTX 2.3 requires frame counts of ``8n + 1``. At 24fps the valid
    durations land on a 0.333s grid (97, 105, 113, 121, ... frames).
    When the planner produces arbitrary float durations from the
    beat/section analysis, the ia2v step rounds to the nearest valid
    frame count, producing clips that are slightly shorter or longer
    than planned. Over 20+ scenes the cumulative drift desynchronises
    the master audio overlay.

    This function snaps durations BEFORE generation so ``calc_ltx_frames``
    returns the exact same value → clips are born at the right length →
    zero drift in the final assembly.

    The last scene absorbs any remaining difference between the snapped
    total and the song duration (so it may not be perfectly grid-aligned,
    but only one scene is off instead of all of them).
    """
    if not scenes:
        return scenes

    for scene in scenes:
        raw = scene["duration"]
        raw_frames = raw * fps
        # Nearest 8n+1
        n = max(1, round((raw_frames - 1) / 8))
        snapped_frames = 8 * n + 1
        scene["duration"] = round(snapped_frames / fps, 6)

    return scenes


def _energy_label(value: float) -> str:
    if value > 0.7:
        return "high"
    elif value > 0.4:
        return "medium"
    elif value > 0.2:
        return "low"
    return "minimal"
