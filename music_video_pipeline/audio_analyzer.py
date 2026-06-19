"""
Audio Analyzer – inspects a song and produces structured timing, energy,
and mood data that drives the entire visual plan.

Uses librosa for DSP and optionally an LLM for mood/emotion inference.
Designed to be useful even with zero lyrics or user prompt.

Output: analysis/audio_features.json
"""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from . import config
from . import project_manager as pm
from . import llm_backend as llm

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Lazy import for librosa (heavy dependency)
# ---------------------------------------------------------------------------
_librosa = None


def _get_librosa():
    global _librosa
    if _librosa is None:
        import librosa
        _librosa = librosa
    return _librosa


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def analyze(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Run full audio analysis on the project's song file.

    Returns the analysis dict and saves it to disk.
    """
    librosa = _get_librosa()

    song_path = pm.resolve_path(state, state["song_path"])
    if not song_path.exists():
        raise FileNotFoundError(f"Song not found: {song_path}")

    sr = config.get("audio_sample_rate", 22050)
    hop = config.get("beat_hop_length", 512)

    log.info("Loading audio: %s", song_path)
    y, sr_actual = librosa.load(str(song_path), sr=sr, mono=True)
    duration = librosa.get_duration(y=y, sr=sr_actual)
    log.info("Duration: %.1f seconds  Sample rate: %d", duration, sr_actual)

    # ---- BPM and beat detection ----
    log.info("Detecting tempo and beats...")
    tempo, beat_frames = librosa.beat.beat_track(y=y, sr=sr_actual, hop_length=hop)
    # tempo may be an array in newer librosa
    bpm = float(tempo) if np.isscalar(tempo) else float(tempo[0])
    beat_times = librosa.frames_to_time(beat_frames, sr=sr_actual, hop_length=hop).tolist()
    log.info("BPM: %.1f  Beats detected: %d", bpm, len(beat_times))

    # ---- Tempo stability ----
    if len(beat_times) > 2:
        intervals = np.diff(beat_times)
        tempo_stability = 1.0 - float(np.std(intervals) / (np.mean(intervals) + 1e-8))
        tempo_stability = max(0.0, min(1.0, tempo_stability))
    else:
        tempo_stability = 0.5

    # ---- Onset strength / energy curve ----
    log.info("Computing energy curve...")
    onset_env = librosa.onset.onset_strength(y=y, sr=sr_actual, hop_length=hop)
    # Normalise to 0-1
    onset_max = onset_env.max() if onset_env.max() > 0 else 1.0
    onset_norm = (onset_env / onset_max).tolist()
    onset_times = librosa.times_like(onset_env, sr=sr_actual, hop_length=hop).tolist()

    # Resample energy curve to ~1 value per second for readability
    energy_curve = _resample_curve(onset_times, onset_norm, step=1.0)

    # ---- RMS energy ----
    rms = librosa.feature.rms(y=y, hop_length=hop)[0]
    rms_norm = (rms / (rms.max() + 1e-8)).tolist()
    rms_times = librosa.times_like(rms, sr=sr_actual, hop_length=hop).tolist()
    rms_curve = _resample_curve(rms_times, rms_norm, step=1.0)

    # ---- Spectral features for mood hints ----
    log.info("Computing spectral features...")
    spectral_centroid = librosa.feature.spectral_centroid(y=y, sr=sr_actual, hop_length=hop)[0]
    sc_norm = (spectral_centroid / (spectral_centroid.max() + 1e-8)).tolist()
    sc_times = librosa.times_like(spectral_centroid, sr=sr_actual, hop_length=hop).tolist()
    brightness_curve = _resample_curve(sc_times, sc_norm, step=1.0)

    # ---- Dynamic range / peaks ----
    dynamic_peaks = _find_peaks(energy_curve)
    quiet_sections = _find_quiet_sections(energy_curve, threshold=0.25)

    # ---- Section segmentation ----
    log.info("Segmenting song structure...")
    sections = _segment_song(y, sr_actual, hop, duration, energy_curve, beat_times)

    # ---- Intensity changes ----
    intensity_changes = _detect_intensity_changes(energy_curve)

    # ---- Suggested cut rates ----
    section_cut_rates = _suggest_cut_rates(sections, bpm)

    # ---- LLM mood inference ----
    mood_descriptors = _infer_mood(
        bpm, tempo_stability, energy_curve, brightness_curve, sections, duration
    )

    # ---- Assemble output ----
    analysis = {
        "song_file": state["song_path"],
        "duration_seconds": round(duration, 2),
        "sample_rate": sr_actual,

        "bpm": round(bpm, 1),
        "beat_count": len(beat_times),
        "beat_times": [round(t, 3) for t in beat_times],
        "tempo_stability": round(tempo_stability, 3),

        "energy_curve": energy_curve,
        "rms_curve": rms_curve,
        "brightness_curve": brightness_curve,

        "dynamic_peaks": dynamic_peaks,
        "quiet_sections": quiet_sections,
        "intensity_changes": intensity_changes,

        "sections": sections,
        "section_cut_rates": section_cut_rates,

        "mood_descriptors": mood_descriptors,
    }

    # Save
    pm.save_analysis(state, "audio_features.json", analysis)
    state["song_duration_seconds"] = round(duration, 2)
    state["bpm"] = round(bpm, 1)
    state["detected_sections"] = [s["label"] for s in sections]
    pm.save_state(state)

    log.info("Audio analysis complete: %.1fs, %.1f BPM, %d sections",
             duration, bpm, len(sections))
    return analysis


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _resample_curve(
    times: List[float], values: List[float], step: float = 1.0
) -> List[Dict[str, float]]:
    """Downsample a time-value curve to fixed intervals."""
    if not times:
        return []
    result = []
    t = 0.0
    idx = 0
    while t <= times[-1]:
        # Find nearest index
        while idx < len(times) - 1 and times[idx + 1] <= t:
            idx += 1
        val = values[min(idx, len(values) - 1)]
        result.append({"time": round(t, 1), "value": round(val, 3)})
        t += step
    return result


def _find_peaks(
    energy_curve: List[Dict[str, float]], threshold: float = 0.75
) -> List[Dict[str, float]]:
    """Find energy peaks above threshold."""
    peaks = []
    for i, pt in enumerate(energy_curve):
        if pt["value"] >= threshold:
            # Local maximum check
            prev_val = energy_curve[i - 1]["value"] if i > 0 else 0
            next_val = energy_curve[i + 1]["value"] if i < len(energy_curve) - 1 else 0
            if pt["value"] >= prev_val and pt["value"] >= next_val:
                peaks.append({"time": pt["time"], "energy": pt["value"]})
    return peaks


def _find_quiet_sections(
    energy_curve: List[Dict[str, float]], threshold: float = 0.25
) -> List[Dict[str, Any]]:
    """Find contiguous quiet stretches."""
    sections = []
    start = None
    for pt in energy_curve:
        if pt["value"] < threshold:
            if start is None:
                start = pt["time"]
        else:
            if start is not None:
                sections.append({
                    "start": start,
                    "end": pt["time"],
                    "duration": round(pt["time"] - start, 1),
                })
                start = None
    # Close trailing quiet section
    if start is not None and energy_curve:
        sections.append({
            "start": start,
            "end": energy_curve[-1]["time"],
            "duration": round(energy_curve[-1]["time"] - start, 1),
        })
    return sections


def _segment_song(
    y: np.ndarray,
    sr: int,
    hop: int,
    duration: float,
    energy_curve: List[Dict[str, float]],
    beat_times: List[float],
) -> List[Dict[str, Any]]:
    """
    Segment the song into structural sections using spectral change detection
    and energy contour analysis.

    Returns sections with labels like intro, verse, chorus, bridge, outro.
    """
    librosa = _get_librosa()

    # Use librosa's structural segmentation via recurrence / spectral features
    try:
        # Compute chromagram for structural analysis
        chroma = librosa.feature.chroma_cqt(y=y, sr=sr, hop_length=hop)
        # Self-similarity / novelty-based segmentation
        # k must be a positive int; estimate reasonable section count from duration
        # Minimum 4 sections for any song to avoid oversimplified structure
        n_sections = max(4, min(10, int(duration / 15) + 2))
        bounds = librosa.segment.agglomerative(chroma, k=n_sections)
        bound_times = librosa.frames_to_time(bounds, sr=sr, hop_length=hop)
        bound_times = sorted(set([0.0] + bound_times.tolist() + [duration]))
    except Exception as exc:
        log.warning("Agglomerative segmentation failed (%s) – using energy-based fallback", exc)
        bound_times = _energy_based_boundaries(energy_curve, duration)

    # Build section list with energy-based labelling
    sections = []
    for i in range(len(bound_times) - 1):
        start = bound_times[i]
        end = bound_times[i + 1]
        seg_duration = end - start

        # Skip tiny segments
        if seg_duration < 2.0:
            continue

        avg_energy = _avg_energy_in_range(energy_curve, start, end)
        label = _label_section(i, len(bound_times) - 1, start, end, duration, avg_energy)

        sections.append({
            "section_index": len(sections),
            "label": label,
            "start": round(start, 2),
            "end": round(end, 2),
            "duration": round(seg_duration, 2),
            "avg_energy": round(avg_energy, 3),
            "beat_count": sum(1 for b in beat_times if start <= b < end),
        })

    # If segmentation produced nothing useful, create uniform sections
    if len(sections) < 2:
        log.warning("Segmentation produced too few sections – creating uniform segments")
        sections = _uniform_sections(duration, energy_curve, beat_times)

    return sections


def _energy_based_boundaries(
    energy_curve: List[Dict[str, float]], duration: float
) -> List[float]:
    """Fallback: split at major energy transitions."""
    bounds = [0.0]
    if len(energy_curve) < 4:
        # Just split into equal parts
        n_parts = max(3, int(duration / 30))
        for i in range(1, n_parts):
            bounds.append(round(duration * i / n_parts, 2))
        bounds.append(duration)
        return bounds

    values = [p["value"] for p in energy_curve]
    # Detect big jumps
    for i in range(1, len(values)):
        delta = abs(values[i] - values[i - 1])
        if delta > 0.3:
            bounds.append(energy_curve[i]["time"])
    bounds.append(duration)
    return sorted(set(bounds))


def _uniform_sections(
    duration: float,
    energy_curve: List[Dict[str, float]],
    beat_times: List[float],
) -> List[Dict[str, Any]]:
    """Create uniform sections as a fallback."""
    target = 20.0  # ~20s per section
    n = max(3, int(duration / target))
    seg_len = duration / n
    sections = []
    for i in range(n):
        start = i * seg_len
        end = (i + 1) * seg_len
        avg_energy = _avg_energy_in_range(energy_curve, start, end)
        label = _label_section(i, n, start, end, duration, avg_energy)
        sections.append({
            "section_index": i,
            "label": label,
            "start": round(start, 2),
            "end": round(end, 2),
            "duration": round(seg_len, 2),
            "avg_energy": round(avg_energy, 3),
            "beat_count": sum(1 for b in beat_times if start <= b < end),
        })
    return sections


def _avg_energy_in_range(
    energy_curve: List[Dict[str, float]], start: float, end: float
) -> float:
    """Average energy value in a time range."""
    vals = [p["value"] for p in energy_curve if start <= p["time"] < end]
    return sum(vals) / len(vals) if vals else 0.0


def _label_section(
    idx: int, total: int, start: float, end: float,
    duration: float, avg_energy: float,
) -> str:
    """Heuristic section labelling based on position and energy."""
    pos = start / duration if duration > 0 else 0

    # Intro / outro by position
    if pos < 0.08 and idx == 0:
        return "intro"
    if pos > 0.90 and idx >= total - 2:
        return "outro"

    # Bridge: usually 60-80% through, lower energy
    if 0.55 < pos < 0.80 and avg_energy < 0.5:
        return "bridge"

    # High energy = chorus candidate
    if avg_energy > 0.65:
        return "chorus"

    # Medium energy = verse
    if avg_energy > 0.3:
        return "verse"

    # Low energy
    return "breakdown"


def _detect_intensity_changes(
    energy_curve: List[Dict[str, float]],
) -> List[Dict[str, Any]]:
    """Detect significant intensity transitions."""
    changes = []
    if len(energy_curve) < 3:
        return changes

    window = 3
    for i in range(window, len(energy_curve)):
        before = sum(p["value"] for p in energy_curve[i - window : i]) / window
        after_end = min(i + window, len(energy_curve))
        after = sum(p["value"] for p in energy_curve[i : after_end]) / max(1, after_end - i)
        delta = after - before
        if abs(delta) > 0.25:
            changes.append({
                "time": energy_curve[i]["time"],
                "direction": "up" if delta > 0 else "down",
                "magnitude": round(abs(delta), 3),
            })
    return changes


def _suggest_cut_rates(
    sections: List[Dict[str, Any]], bpm: float,
) -> List[Dict[str, Any]]:
    """Suggest visual cut frequency and shot energy per section."""
    result = []
    beats_per_sec = bpm / 60.0

    for sec in sections:
        energy = sec["avg_energy"]
        label = sec["label"]

        # Cut frequency: higher energy = more frequent cuts
        if energy > 0.7:
            cut_rate = "fast"
            cuts_per_sec = beats_per_sec / 2  # cut every 2 beats
        elif energy > 0.4:
            cut_rate = "moderate"
            cuts_per_sec = beats_per_sec / 4  # cut every 4 beats (1 bar)
        else:
            cut_rate = "slow"
            cuts_per_sec = beats_per_sec / 8  # cut every 2 bars

        # Shot energy
        if label in ("chorus",):
            shot_energy = "high"
        elif label in ("verse",):
            shot_energy = "medium"
        elif label in ("bridge", "breakdown"):
            shot_energy = "low"
        elif label == "intro":
            shot_energy = "building"
        elif label == "outro":
            shot_energy = "fading"
        else:
            shot_energy = "medium"

        result.append({
            "section_label": label,
            "start": sec["start"],
            "end": sec["end"],
            "cut_rate": cut_rate,
            "suggested_cuts_per_second": round(cuts_per_sec, 2),
            "shot_energy": shot_energy,
            "visual_density": "dense" if energy > 0.6 else "sparse" if energy < 0.3 else "moderate",
            "motion_intensity": "high" if energy > 0.6 else "low" if energy < 0.3 else "medium",
        })

    return result


def _infer_mood(
    bpm: float,
    tempo_stability: float,
    energy_curve: List[Dict[str, float]],
    brightness_curve: List[Dict[str, float]],
    sections: List[Dict[str, Any]],
    duration: float,
) -> List[str]:
    """Use heuristics + optional LLM to infer mood descriptors."""
    descriptors = []

    avg_energy = sum(p["value"] for p in energy_curve) / max(1, len(energy_curve))
    avg_brightness = sum(p["value"] for p in brightness_curve) / max(1, len(brightness_curve))

    # BPM-based
    if bpm > 140:
        descriptors.append("energetic")
    elif bpm > 110:
        descriptors.append("driving")
    elif bpm > 80:
        descriptors.append("moderate")
    else:
        descriptors.append("slow")

    # Energy-based
    if avg_energy > 0.6:
        descriptors.append("intense")
    elif avg_energy < 0.3:
        descriptors.append("subdued")

    # Brightness
    if avg_brightness > 0.6:
        descriptors.append("bright")
    elif avg_brightness < 0.3:
        descriptors.append("dark")

    # Stability
    if tempo_stability > 0.9:
        descriptors.append("steady")
    elif tempo_stability < 0.6:
        descriptors.append("dynamic")

    # Structural variety
    unique_labels = set(s["label"] for s in sections)
    if len(unique_labels) >= 4:
        descriptors.append("complex-structure")
    elif len(unique_labels) <= 2:
        descriptors.append("repetitive")

    # Duration feel
    if duration > 300:
        descriptors.append("epic")
    elif duration < 150:
        descriptors.append("compact")

    # Try LLM enhancement if available
    try:
        summary = (
            f"Song: {duration:.0f}s, {bpm:.0f} BPM, "
            f"avg energy {avg_energy:.2f}, avg brightness {avg_brightness:.2f}, "
            f"tempo stability {tempo_stability:.2f}, "
            f"sections: {', '.join(s['label'] for s in sections)}"
        )
        llm_moods = llm.chat_quick(
            f"Based on these audio features, suggest 3-5 single-word mood/emotion "
            f"descriptors for this song. Return ONLY a JSON array of strings.\n\n{summary}",
            temperature=0.5,
            max_tokens=200,
            json_mode=True,
        )
        parsed = llm.parse_json_from_llm(llm_moods)
        if isinstance(parsed, list):
            descriptors.extend([str(m).lower().strip() for m in parsed[:5]])
    except Exception as exc:
        log.debug("LLM mood inference skipped: %s", exc)

    # Deduplicate while preserving order
    seen = set()
    unique = []
    for d in descriptors:
        if d not in seen:
            seen.add(d)
            unique.append(d)

    return unique
