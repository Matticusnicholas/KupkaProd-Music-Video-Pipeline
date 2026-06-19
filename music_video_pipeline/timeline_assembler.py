"""
Timeline Assembler – places clips on a sequential timeline, strips
original clip audio, and lays the master song/audio file underneath.

HARD REQUIREMENT: all original clip audio is eliminated and replaced
with the master audio file.  This prevents pops, stitching artifacts,
and audio discontinuities.

Uses FFmpeg for all media operations.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from . import config
from . import project_manager as pm

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def assemble(
    state: Dict[str, Any],
    crossfade: bool = False,
) -> Optional[Path]:
    """
    Assemble all scene clips into a draft video with the master audio track.

    Steps:
    1. Collect all scene clips in timeline order
    2. Trim/pad each clip to target duration
    3. Concatenate video-only clips (strip all clip audio)
    4. Overlay the master audio file as the continuous soundtrack
    5. Export draft video

    Returns path to the assembled video, or None on failure.
    """
    scenes = state.get("scenes", [])
    clips = _collect_clips(state, scenes)
    if not clips:
        log.error("No clips available for assembly")
        return None

    master_audio = pm.resolve_path(
        state, state.get("master_audio_path") or state.get("song_path")
    )
    if not master_audio.exists():
        log.error("Master audio not found: %s", master_audio)
        return None

    project_dir = pm.project_root(state)
    output_dir = project_dir / "output"
    output_dir.mkdir(parents=True, exist_ok=True)
    draft_path = output_dir / "draft_video.mp4"

    log.info("Assembling %d clips with master audio: %s", len(clips), master_audio.name)

    # Build assembly manifest
    manifest = _build_assembly_manifest(clips, scenes, master_audio)
    manifest_path = project_dir / "assembly" / "assembly_manifest.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    if crossfade:
        result = _assemble_crossfade(clips, master_audio, draft_path)
    else:
        result = _assemble_hardcut(clips, master_audio, draft_path)

    if result and result.exists():
        state["draft_video_path"] = f"output/{draft_path.name}"
        pm.save_state(state)
        log.info("Assembly complete: %s", draft_path)
        return draft_path
    else:
        log.error("Assembly failed")
        return None


# ---------------------------------------------------------------------------
# Clip collection
# ---------------------------------------------------------------------------

def _collect_clips(
    state: Dict[str, Any],
    scenes: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Collect clip paths and timing for all scenes with generated clips."""
    clips = []
    for scene in scenes:
        clip_rel = scene.get("clip_path")
        if not clip_rel:
            log.warning("Scene %s has no clip – will be skipped in assembly",
                       scene.get("scene_id"))
            continue

        clip_abs = pm.resolve_path(state, clip_rel)
        if not clip_abs.exists():
            log.warning("Clip file missing: %s", clip_abs)
            continue

        clips.append({
            "scene_id": scene.get("scene_id"),
            "clip_path": str(clip_abs),
            "start": scene.get("start", 0),
            "target_duration": scene.get("target_duration", scene.get("duration", 10)),
            "actual_duration": scene.get("actual_duration"),
            "section": scene.get("section", ""),
        })

    # Sort by start time
    clips.sort(key=lambda c: c["start"])
    return clips


# ---------------------------------------------------------------------------
# Hard-cut assembly
# ---------------------------------------------------------------------------

def _assemble_hardcut(
    clips: List[Dict[str, Any]],
    master_audio: Path,
    output: Path,
) -> Optional[Path]:
    """
    Concatenate clips with hard cuts, strip clip audio, overlay master track.

    Strategy:
    1. Write concat list pointing directly at the source clip files
       (stream-copy, no re-encode — all LTX clips share matching codec
       params so copy is safe and eliminates timestamp drift from re-encode)
    2. FFmpeg concat demuxer -c:v copy → intermediate video (no audio)
    3. Combine intermediate video + master audio → final output

    IMPORTANT: forward-slash paths in concat.txt — the concat demuxer on
    Windows can choke on backslash paths when they contain sequences like
    ``\\t`` that look like escape characters.
    """
    if not _check_ffmpeg():
        return None

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)

        # Step 1: Write concat list directly from source clips (no trim
        # re-encode — the clips are already the right duration from ia2v,
        # and re-encoding introduced timestamp drift that caused blips).
        # Audio is stripped in the concat step via -an.
        concat_list = tmp / "concat.txt"
        valid_count = 0
        with open(concat_list, "w", encoding="utf-8") as f:
            for clip in clips:
                # Forward slashes avoid Windows concat-demuxer escape issues
                safe_path = clip["clip_path"].replace("\\", "/")
                f.write(f"file '{safe_path}'\n")
                valid_count += 1

        if valid_count == 0:
            log.error("No valid clips for concat list")
            return None

        log.info("Concat list: %d clips written to %s", valid_count, concat_list)

        # Step 2: Concat demuxer with stream copy (no re-encode).
        # All LTX ia2v clips share identical codec params (h264 High,
        # same resolution, same fps, same pix_fmt) so copy is safe.
        video_only = tmp / "video_only.mp4"
        cmd = [
            config.FFMPEG_PATH, "-y", "-hide_banner", "-loglevel", "warning",
            "-f", "concat", "-safe", "0",
            "-i", str(concat_list),
            "-c:v", "copy",
            "-an",
            str(video_only),
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        if result.returncode != 0:
            log.warning("Stream-copy concat failed: %s — retrying with re-encode",
                        result.stderr[:500])
            # Fallback: re-encode concat (handles codec mismatches across clips)
            cmd_reencode = [
                config.FFMPEG_PATH, "-y", "-hide_banner", "-loglevel", "warning",
                "-f", "concat", "-safe", "0",
                "-i", str(concat_list),
                "-c:v", config.get("output_video_codec", "libx264"),
                "-preset", "fast",
                "-pix_fmt", "yuv420p",
                "-an",
                str(video_only),
            ]
            result = subprocess.run(cmd_reencode, capture_output=True, text=True, timeout=600)
            if result.returncode != 0:
                log.error("Re-encode concat also failed: %s", result.stderr[:500])
                return None

        # Verify the concat output is reasonable
        vid_dur = _get_duration(video_only)
        expected_dur = sum(c.get("actual_duration") or c["target_duration"] for c in clips)
        if vid_dur is not None:
            log.info("Concat video: %.2fs (expected ~%.2fs from %d clips)",
                     vid_dur, expected_dur, len(clips))
            if vid_dur < expected_dur * 0.5:
                log.warning("Concat output is suspiciously short (%.1fs vs %.1fs expected) "
                            "— check for corrupt clips or path issues in concat.txt",
                            vid_dur, expected_dur)
        else:
            vid_dur = expected_dur

        # Step 3: Combine with master audio
        cmd = [
            config.FFMPEG_PATH, "-y", "-hide_banner", "-loglevel", "warning",
            "-i", str(video_only),
            "-i", str(master_audio),
            "-map", "0:v:0",
            "-map", "1:a:0",
            "-c:v", "copy",
            "-c:a", config.get("output_audio_codec", "aac"),
            "-b:a", "192k",
            "-t", str(vid_dur),
            "-shortest",
            str(output),
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        if result.returncode != 0:
            log.error("Audio merge failed: %s", result.stderr[:500])
            return None

    return output if output.exists() else None


# ---------------------------------------------------------------------------
# Crossfade assembly
# ---------------------------------------------------------------------------

def _assemble_crossfade(
    clips: List[Dict[str, Any]],
    master_audio: Path,
    output: Path,
) -> Optional[Path]:
    """
    Assemble with crossfade transitions between clips.
    Falls back to hard-cut if crossfade fails.
    """
    xfade_dur = config.get("crossfade_duration", 0.3)

    if len(clips) < 2:
        return _assemble_hardcut(clips, master_audio, output)

    if not _check_ffmpeg():
        return None

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)

        # For crossfade, we need to re-encode clips so ffmpeg can decode
        # frames for the xfade filter. Use stream-copy trim first (fast),
        # then the xfade filter handles decode + re-encode.
        trimmed = []
        for i, clip in enumerate(clips):
            t = tmp / f"trimmed_{i:03d}.mp4"
            cmd = [
                config.FFMPEG_PATH, "-y", "-hide_banner", "-loglevel", "warning",
                "-i", clip["clip_path"],
                "-t", str(clip["target_duration"]),
                "-an", "-c:v", "copy",
                str(t),
            ]
            subprocess.run(cmd, capture_output=True, timeout=120)
            if not t.exists():
                log.warning("Copy-trim failed for clip %d – trying re-encode", i)
                cmd2 = [
                    config.FFMPEG_PATH, "-y", "-hide_banner", "-loglevel", "warning",
                    "-i", clip["clip_path"],
                    "-t", str(clip["target_duration"]),
                    "-an",
                    "-c:v", config.get("output_video_codec", "libx264"),
                    "-preset", "fast",
                    "-pix_fmt", "yuv420p",
                    str(t),
                ]
                subprocess.run(cmd2, capture_output=True, timeout=120)
            if t.exists():
                trimmed.append(t)

        if len(trimmed) < 2:
            log.warning("Too few clips for crossfade – falling back to hard cut")
            return _assemble_hardcut(clips, master_audio, output)

        # Build xfade filter chain
        try:
            durations = []
            for t in trimmed:
                d = _get_duration(t)
                durations.append(d if d else clips[trimmed.index(t)]["target_duration"])

            inputs = []
            filter_parts = []
            cumulative_offset = 0.0

            for i in range(len(trimmed)):
                inputs.extend(["-i", str(trimmed[i]).replace("\\", "/")])

            # Chain xfade filters
            for i in range(len(trimmed) - 1):
                if i == 0:
                    src = "[0:v]"
                else:
                    src = f"[v{i}]"

                offset = cumulative_offset + durations[i] - xfade_dur
                dst = f"[{i + 1}:v]"

                if i == len(trimmed) - 2:
                    out = "[vout]"
                else:
                    out = f"[v{i + 1}]"

                filter_parts.append(
                    f"{src}{dst}xfade=transition=fade:duration={xfade_dur}:offset={offset:.3f}{out}"
                )
                cumulative_offset = offset

            filter_str = ";".join(filter_parts)
            video_only = tmp / "xfade_video.mp4"

            cmd = (
                [config.FFMPEG_PATH, "-y", "-hide_banner", "-loglevel", "warning"]
                + inputs
                + ["-filter_complex", filter_str, "-map", "[vout]",
                   "-c:v", config.get("output_video_codec", "libx264"),
                   "-preset", "fast", "-pix_fmt", "yuv420p", "-an",
                   str(video_only)]
            )
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
            if result.returncode != 0:
                log.warning("Crossfade failed: %s – falling back to hard cut", result.stderr[:300])
                return _assemble_hardcut(clips, master_audio, output)

        except Exception as exc:
            log.warning("Crossfade build error: %s – falling back", exc)
            return _assemble_hardcut(clips, master_audio, output)

        # Merge with master audio
        vid_dur = _get_duration(video_only)
        if vid_dur is None:
            vid_dur = sum(c["target_duration"] for c in clips)

        cmd = [
            config.FFMPEG_PATH, "-y", "-hide_banner", "-loglevel", "warning",
            "-i", str(video_only),
            "-i", str(master_audio),
            "-map", "0:v:0", "-map", "1:a:0",
            "-c:v", "copy",
            "-c:a", config.get("output_audio_codec", "aac"),
            "-b:a", "192k",
            "-t", str(vid_dur),
            "-shortest",
            str(output),
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        if result.returncode != 0:
            log.error("Audio merge failed: %s", result.stderr[:500])
            return None

    return output if output.exists() else None


# ---------------------------------------------------------------------------
# Assembly manifest
# ---------------------------------------------------------------------------

def _build_assembly_manifest(
    clips: List[Dict[str, Any]],
    scenes: List[Dict[str, Any]],
    master_audio: Path,
) -> Dict[str, Any]:
    """Build a detailed assembly manifest."""
    total_dur = sum(c["target_duration"] for c in clips)
    return {
        "total_clips": len(clips),
        "total_duration": round(total_dur, 2),
        "master_audio": str(master_audio),
        "audio_handling": "all_clip_audio_stripped_master_track_only",
        "clips": [
            {
                "scene_id": c["scene_id"],
                "clip_path": c["clip_path"],
                "timeline_start": c["start"],
                "target_duration": c["target_duration"],
                "section": c["section"],
            }
            for c in clips
        ],
    }


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

def _check_ffmpeg() -> bool:
    """Verify FFmpeg is available."""
    try:
        result = subprocess.run(
            [config.FFMPEG_PATH, "-version"], capture_output=True, timeout=10,
        )
        return result.returncode == 0
    except Exception:
        log.error("FFmpeg not found – install it and ensure it's on PATH")
        return False


def _get_duration(path: Path) -> Optional[float]:
    """Get media duration using ffprobe."""
    try:
        cmd = [
            config.FFPROBE_PATH, "-v", "quiet",
            "-print_format", "json",
            "-show_format",
            str(path),
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        if result.returncode == 0:
            data = json.loads(result.stdout)
            return float(data["format"]["duration"])
    except Exception:
        pass
    return None


def get_clip_timeline(state: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    Return the clip timeline: ordered list of clips with timing info.
    Useful for inspection and GUI display.
    """
    scenes = state.get("scenes", [])
    timeline = []
    cursor = 0.0
    for scene in scenes:
        clip = scene.get("clip_path")
        dur = scene.get("target_duration", scene.get("duration", 10))
        timeline.append({
            "scene_id": scene.get("scene_id"),
            "start": round(cursor, 3),
            "duration": round(dur, 3),
            "end": round(cursor + dur, 3),
            "clip_path": clip,
            "status": scene.get("status", "pending"),
            "section": scene.get("section", ""),
        })
        cursor += dur
    return timeline
