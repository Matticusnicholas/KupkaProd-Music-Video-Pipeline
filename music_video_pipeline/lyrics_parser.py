"""
Lyrics Parser – analyses lyrics text for structure, imagery, motifs,
and visual interpretation opportunities.

Designed to work with or without an LLM.  Heuristic analysis runs first;
LLM enrichment is attempted if available.

Output: analysis/lyrics_analysis.json
"""

from __future__ import annotations

import json
import logging
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional

from . import config
from . import project_manager as pm
from . import llm_backend as llm

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def analyze(state: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """
    Analyze lyrics if available.  If no lyrics file exists, attempts to
    transcribe from the audio using Whisper.

    Saves output to analysis/lyrics_analysis.json.
    """
    lyrics_rel = state.get("lyrics_path")
    raw_text = None

    if lyrics_rel:
        lyrics_path = pm.resolve_path(state, lyrics_rel)
        if lyrics_path.exists():
            raw_text = lyrics_path.read_text(encoding="utf-8", errors="replace").strip()

    # No lyrics file (or empty) — try Whisper transcription from audio
    if not raw_text:
        song_rel = state.get("master_audio_path") or state.get("song_path")
        if song_rel:
            raw_text = _transcribe_audio(pm.resolve_path(state, song_rel), state)

    if not raw_text:
        log.info("No lyrics file and transcription unavailable – skipping lyrics analysis")
        return None

    log.info("Analyzing lyrics (%d chars)", len(raw_text))

    # ---- Structural parsing ----
    lines = _split_lines(raw_text)
    stanzas = _split_stanzas_from_raw(raw_text)
    repeated_phrases = _find_repeated_phrases(lines)
    chorus_candidates = _find_chorus_candidates(stanzas, repeated_phrases)

    # ---- Word-level analysis ----
    words = _extract_words(raw_text)
    word_freq = Counter(w.lower() for w in words if len(w) > 3)
    nouns, verbs, settings_words, imagery_words = _categorize_words(words)
    motifs = _find_motifs(word_freq, imagery_words)

    # ---- Heuristic emotional analysis ----
    emotional_tags = _heuristic_emotion(raw_text, word_freq)

    # ---- Interpretation modes ----
    interpretation = _suggest_interpretation(
        raw_text, repeated_phrases, imagery_words, emotional_tags
    )

    analysis = {
        "lyrics_file": lyrics_rel,
        "total_lines": len(lines),
        "total_stanzas": len(stanzas),
        "total_words": len(words),

        "stanzas": [
            {
                "stanza_index": i,
                "lines": s,
                "line_count": len(s),
                "is_chorus_candidate": i in chorus_candidates,
            }
            for i, s in enumerate(stanzas)
        ],

        "repeated_phrases": repeated_phrases,
        "chorus_candidates": [stanzas[i] for i in chorus_candidates if i < len(stanzas)],

        "emotional_content": emotional_tags,
        "imagery_words": imagery_words[:30],
        "nouns": nouns[:30],
        "verbs": verbs[:30],
        "settings_words": settings_words[:20],
        "recurring_motifs": motifs,

        "interpretation_suggestions": interpretation,

        "word_frequency_top30": word_freq.most_common(30),

        # Timed segments from Whisper (for timeline scene cuts at lyric boundaries)
        "whisper_segments": state.get("whisper_segments", []),
        "lyrics_source": state.get("lyrics_source", "file"),
    }

    # ---- LLM enrichment ----
    analysis = _llm_enrich(raw_text, analysis)

    pm.save_analysis(state, "lyrics_analysis.json", analysis)
    log.info("Lyrics analysis complete: %d lines, %d stanzas, %d motifs",
             len(lines), len(stanzas), len(motifs))
    return analysis


# ---------------------------------------------------------------------------
# Audio transcription (Whisper)
# ---------------------------------------------------------------------------

def _transcribe_audio(audio_path: Path, state: Dict[str, Any]) -> Optional[str]:
    """
    Transcribe lyrics from audio using faster-whisper (CTranslate2).

    faster-whisper has no PyTorch dependency and decodes audio via bundled
    PyAV (no system ffmpeg required), which keeps this fork light and
    cross-device. It auto-selects CUDA when available, else CPU.
    """
    try:
        from faster_whisper import WhisperModel
    except ImportError:
        log.info("faster-whisper not installed – cannot auto-transcribe "
                 "(pip install faster-whisper). You can also drop a lyrics .txt "
                 "in the project's input/ folder instead.")
        return None

    if not audio_path.exists():
        log.warning("Audio file not found for transcription: %s", audio_path)
        return None

    log.info("Transcribing lyrics from audio with faster-whisper...")
    try:
        # device="auto" → CUDA if present, else CPU. compute_type="default"
        # lets CTranslate2 pick a sane precision per device.
        model = WhisperModel("base", device="auto", compute_type="default")
        seg_iter, info = model.transcribe(str(audio_path), language=None)
        segments = list(seg_iter)  # generator → materialize once
        text = " ".join(s.text.strip() for s in segments if s.text).strip()

        if not text or len(text) < 10:
            log.info("Transcription returned no meaningful text – song may be instrumental")
            return None

        log.info("faster-whisper transcribed %d characters (lang=%s)",
                 len(text), getattr(info, "language", "?"))

        # Save timed segments for timeline planning (scene cuts at lyric boundaries)
        if segments:
            timed = [
                {"start": round(s.start, 2), "end": round(s.end, 2),
                 "text": s.text.strip()}
                for s in segments if s.text and s.text.strip()
            ]
            state["whisper_segments"] = timed
            log.info("faster-whisper: %d timed segments (%.1fs – %.1fs)",
                     len(timed), timed[0]["start"] if timed else 0,
                     timed[-1]["end"] if timed else 0)

        # Save transcription for future runs
        lyrics_dest = pm.resolve_path(state, "input/lyrics_transcribed.txt")
        lyrics_dest.parent.mkdir(parents=True, exist_ok=True)
        lyrics_dest.write_text(text, encoding="utf-8")
        state["lyrics_path"] = "input/lyrics_transcribed.txt"
        state["lyrics_source"] = "whisper_transcription"
        log.info("Saved transcription → %s", lyrics_dest)

        return text
    except Exception as exc:
        log.warning("Whisper transcription failed: %s", exc)
        return None


# ---------------------------------------------------------------------------
# Text parsing helpers
# ---------------------------------------------------------------------------

def _split_lines(text: str) -> List[str]:
    """Split into non-empty lines."""
    return [l.strip() for l in text.splitlines() if l.strip()]


def _split_stanzas(lines: List[str]) -> List[List[str]]:
    """Group lines into stanzas (separated by blank lines in original text)."""
    # Re-split on original text to preserve blank-line boundaries
    stanzas: List[List[str]] = []
    current: List[str] = []
    # Use a simple approach: if a line is non-empty, add it; blank = boundary
    for line in lines:
        current.append(line)
    # Actually re-parse from original grouping
    return [current] if current else []


def _split_stanzas_from_raw(text: str) -> List[List[str]]:
    """Split raw text into stanzas by blank lines."""
    stanzas = []
    current: List[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        if stripped:
            current.append(stripped)
        else:
            if current:
                stanzas.append(current)
                current = []
    if current:
        stanzas.append(current)
    return stanzas


def _find_repeated_phrases(lines: List[str], min_count: int = 2) -> List[Dict[str, Any]]:
    """Find phrases that repeat across lines."""
    normalized = [re.sub(r"[^\w\s]", "", l.lower()).strip() for l in lines]
    counts = Counter(normalized)
    repeated = []
    for phrase, count in counts.most_common():
        if count >= min_count and len(phrase.split()) >= 2:
            repeated.append({"phrase": phrase, "count": count})
    return repeated[:20]


def _find_chorus_candidates(
    stanzas: List[List[str]], repeated_phrases: List[Dict[str, Any]],
) -> List[int]:
    """Identify stanza indices that are likely chorus sections."""
    if not stanzas:
        return []

    repeated_set = {r["phrase"] for r in repeated_phrases}
    scores = []
    for i, stanza in enumerate(stanzas):
        score = 0
        for line in stanza:
            norm = re.sub(r"[^\w\s]", "", line.lower()).strip()
            if norm in repeated_set:
                score += 2
        scores.append((i, score))

    # Stanzas with highest repeat scores
    scores.sort(key=lambda x: x[1], reverse=True)
    threshold = max(2, scores[0][1] * 0.5) if scores and scores[0][1] > 0 else 2
    return [i for i, s in scores if s >= threshold]


def _extract_words(text: str) -> List[str]:
    """Extract all words from text."""
    return re.findall(r"\b[a-zA-Z']+\b", text)


# ---------------------------------------------------------------------------
# Word categorization (heuristic – no NLP library required)
# ---------------------------------------------------------------------------

_SETTING_WORDS = {
    "city", "street", "road", "room", "house", "home", "sky", "ocean", "sea",
    "mountain", "forest", "rain", "sun", "moon", "night", "day", "morning",
    "evening", "dark", "light", "shadow", "window", "door", "wall", "garden",
    "church", "river", "beach", "desert", "field", "bridge", "tower", "heaven",
    "hell", "earth", "world", "space", "star", "cloud", "storm", "wind",
    "snow", "fire", "water", "underground", "highway", "alley", "bar", "club",
    "stage", "bedroom", "kitchen", "roof", "basement", "mirror", "throne",
}

_IMAGERY_WORDS = {
    "blood", "tears", "flame", "ice", "glass", "gold", "silver", "diamond",
    "rose", "thorn", "crown", "chain", "mask", "ghost", "angel", "demon",
    "smoke", "dust", "ash", "crystal", "velvet", "silk", "steel", "stone",
    "bone", "skin", "heart", "eye", "hand", "wing", "feather", "blade",
    "sword", "gun", "bullet", "poison", "wound", "scar", "tattoo", "halo",
    "shadow", "reflection", "echo", "whisper", "scream", "silence", "void",
    "abyss", "labyrinth", "prison", "cage", "key", "lock", "gate", "veil",
    "neon", "chrome", "static", "pixel", "glitch", "hologram", "wire",
}

_EMOTION_LEXICON = {
    "love": "love", "hate": "anger", "cry": "sadness", "laugh": "joy",
    "smile": "joy", "die": "death", "kill": "violence", "fight": "aggression",
    "pray": "spiritual", "dream": "dreamlike", "scream": "intensity",
    "whisper": "intimacy", "burn": "passion", "freeze": "isolation",
    "drown": "despair", "fly": "freedom", "fall": "loss", "rise": "hope",
    "break": "pain", "heal": "recovery", "run": "urgency", "wait": "longing",
    "miss": "longing", "fear": "fear", "hope": "hope", "trust": "trust",
    "betray": "betrayal", "forget": "loss", "remember": "nostalgia",
    "alone": "isolation", "together": "connection", "free": "freedom",
    "trapped": "confinement", "lost": "confusion", "found": "discovery",
    "dark": "darkness", "bright": "brightness", "cold": "coldness",
    "warm": "warmth", "empty": "emptiness", "full": "abundance",
}


def _categorize_words(words: List[str]):
    """Categorize words into nouns, verbs, settings, and imagery."""
    lower_words = [w.lower() for w in words]
    freq = Counter(lower_words)

    settings = [w for w in freq if w in _SETTING_WORDS]
    imagery = [w for w in freq if w in _IMAGERY_WORDS]

    # Rough noun/verb split (heuristic – not POS tagging)
    nouns = [w for w, c in freq.most_common(100)
             if len(w) > 3 and w not in {"that", "this", "with", "from", "your", "they",
                                          "them", "have", "been", "will", "just", "like",
                                          "when", "what", "where", "were", "than"}]
    verbs = [w for w in freq if w in _EMOTION_LEXICON or w.endswith("ing") or w.endswith("ed")]

    return nouns[:30], verbs[:30], settings, imagery


def _find_motifs(
    word_freq: Counter, imagery_words: List[str],
) -> List[Dict[str, Any]]:
    """Identify recurring visual/symbolic motifs."""
    motifs = []
    for word in imagery_words:
        count = word_freq.get(word, 0)
        if count >= 1:
            motifs.append({
                "word": word,
                "count": count,
                "visual_potential": "high" if word in _IMAGERY_WORDS else "medium",
            })
    motifs.sort(key=lambda m: m["count"], reverse=True)
    return motifs[:15]


def _heuristic_emotion(text: str, word_freq: Counter) -> List[str]:
    """Tag emotional content using the emotion lexicon."""
    emotions = Counter()
    for word, emotion in _EMOTION_LEXICON.items():
        if word in word_freq:
            emotions[emotion] += word_freq[word]
    return [e for e, _ in emotions.most_common(8)]


def _suggest_interpretation(
    text: str,
    repeated_phrases: List[Dict[str, Any]],
    imagery_words: List[str],
    emotional_tags: List[str],
) -> List[Dict[str, str]]:
    """Suggest interpretation modes for visual treatment."""
    suggestions = []

    has_narrative = any(w in text.lower() for w in ["told", "said", "went", "came", "walked", "drove", "met"])
    has_abstract = len(imagery_words) > 5
    has_repetition = len(repeated_phrases) > 3

    if has_narrative:
        suggestions.append({
            "mode": "literal_narrative",
            "description": "Lyrics suggest a story that can be visualised sequentially",
            "confidence": "medium",
        })

    if has_abstract:
        suggestions.append({
            "mode": "symbolic_narrative",
            "description": "Rich imagery words suggest symbolic/metaphorical visual treatment",
            "confidence": "high" if len(imagery_words) > 10 else "medium",
        })

    suggestions.append({
        "mode": "performance_montage",
        "description": "Artist/subject performance intercut with mood visuals",
        "confidence": "medium",
    })

    if has_abstract or "dreamlike" in emotional_tags:
        suggestions.append({
            "mode": "surreal_interpretation",
            "description": "Abstract or dreamlike imagery driven by emotional tone",
            "confidence": "medium",
        })

    if has_repetition:
        suggestions.append({
            "mode": "hybrid_treatment",
            "description": "Mix of literal and symbolic – chorus visuals repeat with variation",
            "confidence": "high" if has_repetition and has_narrative else "medium",
        })

    return suggestions


# ---------------------------------------------------------------------------
# LLM enrichment
# ---------------------------------------------------------------------------

_LLM_LYRICS_SYSTEM = """\
You are a music video director analyzing song lyrics.
Your job is to extract visual concepts, symbolic meanings, and imagery
that can drive a music video visual plan.

Return ONLY valid JSON with these fields:
{
  "symbolic_concepts": ["concept1", "concept2", ...],
  "visual_scenes_suggested": ["scene description 1", ...],
  "dominant_emotion": "one word",
  "narrative_type": "linear|fragmented|abstract|cyclical|none",
  "visual_motifs": ["motif1", "motif2", ...],
  "literal_vs_abstract_balance": "mostly_literal|balanced|mostly_abstract",
  "recommended_treatment": "one of: literal_narrative, symbolic_narrative, performance_montage, surreal_interpretation, hybrid_treatment"
}
"""


def _llm_enrich(raw_text: str, analysis: Dict[str, Any]) -> Dict[str, Any]:
    """Try to enhance analysis with LLM insights."""
    try:
        response = llm.chat_quick(
            f"Analyze these lyrics for music video planning:\n\n{raw_text[:3000]}",
            system=_LLM_LYRICS_SYSTEM,
            temperature=0.5,
            max_tokens=2048,
            json_mode=True,
        )
        enrichment = llm.parse_json_from_llm(response)
        if isinstance(enrichment, dict):
            analysis["llm_enrichment"] = enrichment
            log.info("LLM enrichment added: %d keys", len(enrichment))
    except Exception as exc:
        log.debug("LLM lyrics enrichment skipped: %s", exc)
        analysis["llm_enrichment"] = None

    return analysis
