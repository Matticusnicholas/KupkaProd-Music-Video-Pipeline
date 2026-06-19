# KupkaProd Music Video Pipeline — Project Guide for Claude

> **Read this first.** This file is the ground-truth orientation for any
> Claude session working in `music_video_pipeline/`. It captures the
> architecture, footguns, config knobs, and recent feature additions so
> you don't have to re-derive them from code every session.

## Purpose

AI-assisted music video production pipeline. User provides a song (+ optional
lyrics + optional creative direction); pipeline produces a finished music
video by generating keyframes, turning them into motion clips via LTX 2.3
ia2v (image+audio→video), and assembling everything with the master audio
track overlaid.

Target user is the repo owner (Matt Kupka) running locally on Windows
with an NVIDIA GPU + ComfyUI. Not a multi-user product.

## Runtime layout

- **Platform**: Windows 11, `bash` shell (use Unix syntax, forward slashes)
- **Python package**: `music_video_pipeline/` — run as `python -m music_video_pipeline`
- **Main entry points**:
  - `python -m music_video_pipeline --gui` (tkinter launcher — preferred)
  - `python -m music_video_pipeline --project NAME --song SONG.mp3` (CLI)
- **Config**: `music_video_pipeline/user_settings.json` — overrides `config.DEFAULTS`
- **Project output root**: `music_video_pipeline/output/<project_name>/`

## External dependencies

- **Ollama** (local LLM) for creative_director, timeline_planner, scene_prompt_gen — auto-launched by `agent.preflight()`. Primary model is whatever is in `ollama_model_creative` (gemma3:27b default).
- **OpenRouter** (optional override for text + image) — has its own checkbox. When enabled for images, overrides ComfyUI's Z-Image Turbo for keyframes. User's preferred image model: `google/gemini-2.5-flash-image`.
- **ComfyUI** (local) at `127.0.0.1:8188` — required for LTX 2.3 video generation and optionally for Z-Image Turbo keyframes. Launcher path in `user_settings.json:comfyui_launcher`. Agent auto-launches it if needed.
- **ffmpeg / ffprobe** — used by `timeline_assembler`, `render_exporter`, and (new) `ia2v_handoff` last-frame extraction. `config._find_ffmpeg()` prefers the ComfyUI-bundled copy over system PATH.
- **librosa, whisper** — audio analysis and lyrics transcription.

## Pipeline stages (`config.STAGES`)

Canonical ordering. Each stage writes to `project_state.json` and on completion is appended to `stages_completed`. Resume logic skips completed stages.

| # | Stage | Module | Produces |
|---|---|---|---|
| 0 | `project_init` | `project_manager` | folder scaffold + blank state |
| 1 | `audio_analysis` | `audio_analyzer` | `analysis/audio_features.json` (BPM, sections, energy) |
| 2 | `lyrics_analysis` | `lyrics_parser` | whisper transcription + motifs |
| 3 | `creative_direction` | `creative_director` | `analysis/creative_treatment.json` (style, characters, palette) |
| 4 | `timeline_planning` | `timeline_planner` | `state["scenes"]` with start/end/section/energy |
| 5 | `scene_prompts` | `scene_prompt_gen` | per-scene `prompt_text` (Z-Image Turbo-tuned) + `scene_meta.json` |
| 6 | `image_ingest` | `image_ingest` | `scenes/<sid>/candidate_images/*.png`, `scene["keyframe_candidates"]` |
| 7 | `image_selection` | `image_ingest.rank_and_select` | `scene["selected_image"]` |
| 8 | `ia2v_handoff` | `ia2v_handoff` | per-scene video clips → `scene["clip_path"]` |
| 9 | `timeline_assembly` | `timeline_assembler` | `output/draft_video.mp4` → `state["draft_video_path"]` |
| 10 | `render_export` | `render_exporter` | `output/final.mp4` → `state["final_video_path"]` |

## Module responsibilities (quick reference)

- **`agent.py`** — orchestrator. `agent.run()` loads state, preflights, loops through `_run_stage` for each pending stage, saves state on exit. CLI argparse lives here too.
- **`config.py`** — defaults + user settings merge + FFmpeg discovery. Don't bypass `config.get()` / `config.set()` for persisted settings.
- **`project_manager.py`** — project scaffolding, `load_project`, `save_state`, `mark_stage_complete`, `is_stage_complete`, `resolve_path`. All file I/O for state goes through here.
- **`resume_manager.py`** — `stages_to_run`, `reset_from`, `stage_status`, `print_status`. The `reset_from` helper also wipes in-state progress pointers (`clip_path`, `selected_image`, etc.) so old broken projects don't auto-complete from stale state.
- **`audio_analyzer.py`** — librosa-based feature extraction (duration, BPM, beats, sections, energy curve, spectral features).
- **`lyrics_parser.py`** — whisper transcription + LLM enrichment for motifs/structure.
- **`creative_director.py`** — generates a creative treatment JSON with visual_style, treatment_type, subject_suggestions (characters), color_palette, motifs, etc. Uses multi-candidate scoring.
- **`timeline_planner.py`** — splits the song into scenes based on sections + energy, enforces min/max scene duration, subdivides long sections.
- **`scene_prompt_gen.py`** — **Z-Image Turbo-tuned** system prompts. Batch + per-scene fallback. Enforces 120–220 word prompts, 6-category hierarchical structure, positive-only quality constraints.
- **`image_ingest.py`** — keyframe generation (ComfyUI/Z-Image Turbo OR OpenRouter/Gemini) + vision-based ranking/selection.
- **`comfyui_client.py`** — ComfyUI HTTP client, workflow builders for keyframe (Z-Image Turbo, `build_keyframe_workflow`) and ia2v (LTX 2.3, `build_ia2v_workflow`). Static `calc_ltx_frames()` enforces the `8n+1` frame-count rule.
- **`ia2v_handoff.py`** — manifest builder + LTX backend adapter + execution loop. Now supports chain modes (see below).
- **`timeline_assembler.py`** — ffmpeg concat demuxer; strips ALL clip audio and overlays master audio. Hard-cut or crossfade.
- **`render_exporter.py`** — final encode + optional quality evaluation.
- **`gui.py`** — tkinter launcher. Persists settings to `user_settings.json` on toggle AND re-syncs before launching the pipeline thread.
- **`llm_backend.py`** — Ollama/OpenRouter abstraction. `chat_quick`, `parse_json_from_llm`, `generate_image_openrouter`, `is_openrouter_image_active`, `ensure_ollama_running`.

## Critical rules for future Claudes

### Z-Image Turbo (local keyframes) specifics

- **No negative prompts.** Z-Image Turbo is a distilled S3-DiT with `guidance_scale=0.0`. It ignores classifier-free guidance, so negative prompts do nothing. All constraints must be phrased positively inside `prompt_text`. `build_keyframe_workflow` correctly passes only positive prompt + seed + resolution.
- **Short `no X` content exclusions still work** ("no text, no watermark, no logos") because the text encoder handles them as positive conditioning. Quality descriptors must still be positive ("sharp focus" not "not blurry").
- **Prompts should be 120–220 words** in a fixed 8-section camera-direction structure (shot → subject → action → environment → lighting → color+materials → style → quality boosters). System prompts in `scene_prompt_gen.py:25-127` enforce this.
- **`NEGATIVE_PROMPT` in config.py is only used by LTX 2.3 ia2v (video)**, NOT by Z-Image Turbo. Don't "helpfully" add it to the keyframe workflow.

### LTX 2.3 frame math

- Frame count MUST be `8n+1` at target_fps (default 24fps). Use `ComfyUIClient.calc_ltx_frames(duration_sec, fps)`.
- At 24fps: 97 frames = ~4s, 121 = ~5s, 145 = ~6s. Chunk calls are kept at 4s by default to stay fast and memory-light.

### Silent-skip prevention (learned the hard way)

Previously every stage in `agent.py:_run_stage` would mark itself complete unconditionally, even when the actual work failed. This caused a project where the user forgot the "Use ComfyUI" checkbox to show `11/11 stages complete` with zero videos generated. **Fixed** by making these stages raise `RuntimeError` on hard failure:

- `ia2v_handoff` — raises if no ComfyUI client OR if `execute_ia2v` produced 0 clips
- `timeline_assembly` — raises if `assemble()` returned None
- `render_export` — raises if `export_final()` returned None

When adding new stages or modifying existing ones, **don't silently log a warning and return**. Raise. The loop in `agent.py:235` catches exceptions and does NOT call `mark_stage_complete`, which is the correct behavior.

### Resume + reset mechanics

- `stages_completed` is an array in `project_state.json` — the ONLY source of truth for what's been run.
- But several stages also write in-state pointers (`scene.clip_path`, `scene.selected_image`, `state.draft_video_path`, etc.) that can cause downstream stages to false-skip if reset badly. `resume_manager._STAGE_RESET_KEYS` maps each stage to its progress markers and `reset_stage` wipes them together with the `stages_completed` entry. Asset FILES on disk are never touched — only the in-state pointers.
- The GUI has a **"Start From Stage" dropdown** that lets the user pick any stage. Selecting a stage (not the default `(auto)`) triggers `rm.reset_from(state, picked_stage)` before running, which is the correct way to re-run a broken stage without losing upstream assets.
- If all stages are marked complete AND user clicks Resume with the dropdown at `(auto)`, the GUI shows a warning messagebox telling them to pick a stage — don't silently no-op.

### State file vs asset files

State file pointers (`scene.clip_path`, etc.) can get out of sync with disk reality. Always trust `file.exists()` over state for "is this artifact actually here?" checks. The `ia2v_handoff.execute_ia2v` resume path uses this pattern — it short-circuits only if the clip file actually exists on disk.

## Recent feature additions (from current Claude session)

### 1. Stage dropdown + reset-with-wipe (`gui.py`, `resume_manager.py`)

The GUI's "Start From Stage" dropdown. Picking a stage calls `rm.reset_from(state, stage)` which:
1. Removes that stage and all downstream stages from `stages_completed`
2. Clears associated in-state progress markers (`clip_path`, `selected_image`, `draft_video_path`, `final_video_path`, `scene.status`) via `_clear_stage_progress_markers()`
3. Logs how many fields were wiped
4. **Never touches asset files on disk** — only the pointers in JSON

This is the correct way to re-run part of a pipeline on an old project without losing generated images/clips.

### 2. Silent-skip prevention (`agent.py`)

See "Critical rules" above. Three stages now raise on hard failure instead of marking themselves complete.

### 3. Z-Image Turbo-tuned scene prompt generation (`scene_prompt_gen.py`)

Complete rewrite of `_PROMPT_WRITER_SYSTEM` and `_BATCH_PROMPT_SYSTEM` around a shared `_ZIMAGE_TURBO_RULES` block. Key rules enforced:

- 120–220 word target (Z-Image Turbo sweet spot is 80–250 words)
- 8-section camera-direction structure
- Positive quality constraints only
- Short `no X` allowed for content exclusion only
- Explicit texture/material keywords required (avoids plasticy output)
- Forbids contradictory style mashups
- 3–5 distinct visual concepts per prompt

Sources used to derive these rules: Tongyi-MAI HuggingFace PROMPTING GUIDE discussion #8, fal.ai Z-Image Turbo guide, illuminatianon's gist.

### 4. Clip extension / continuous video modes (`ia2v_handoff.py`, `image_ingest.py`, `gui.py`, `config.py`)

**Two stackable chain modes** that minimize image-gen cost and produce longer continuous motion:

#### Extend Scene mode (`extend_scene_mode: bool`)
Within each scene, generates the clip as a chain of shorter LTX calls (`extend_chunk_duration` seconds each, default 4s). Each chunk after the first uses the last frame of the previous chunk (ffmpeg-extracted) as its starting image. All chunks share the scene's prompt. Concat-demuxer-stitched into the scene's final clip. Saves LTX memory, keeps it in its fast regime.

#### Continuous Video mode (`continuous_video_mode: bool`)
Stacks on top of Extend Scene. Only **one** keyframe is generated for the entire song — scene 1's. Scenes 2..N start from the last frame of the previous scene's final clip. Each scene still honors its own prompt and audio slice. Produces a single unbroken visual chain across the whole song. **Massive image-gen savings** (1 image API call instead of N).

#### Key helpers added to `ia2v_handoff.py`
- `_extract_last_frame(video_path, output_png)` — ffmpeg `-sseof -0.1 -frames:v 1` for robust last-frame extraction
- `_concat_video_parts(parts, output)` — ffmpeg concat demuxer with `-c copy` (stream-copy, lossless, fast)
- `_plan_chunks(total, chunk)` — splits duration into chunks, folds tiny tails (<1s) into the last chunk
- `_update_scene_clip_state(state, sid, ...)` — deduped scene state writer
- `execute_ia2v` rewritten to support all three modes (default, extend, continuous) with a `rolling_start_frame` variable that tracks the frame to use as the starting image for the NEXT scene when continuous mode is on.

#### Drift caveat
Chained generations drift the subject's appearance/pose over time. The prompt is re-applied every chunk so the LLM's direction pulls it back, but don't expect photographic identity preservation across multi-minute continuous chains. This is a fundamental ia2v limitation. For identity-critical content, use character-reference images (planned feature, see below).

### 5. Planned but NOT built: character reference images

User wants to pass per-character reference PNGs to Gemini 2.5 Flash Image for consistent character output. Design is documented but not implemented. Key facts:

- Current `generate_image_openrouter` in `llm_backend.py:222` sends plain text only — needs multi-part content list with base64-encoded images to support refs
- OpenRouter + Gemini 2.5 Flash Image DO support multi-image input conditioning (confirmed)
- Z-Image Turbo local does NOT natively support reference images (would need IP-Adapter/ComfyUI workflow rework)
- The `project/input/optional_reference_images/` subdir is already scaffolded in `project_manager.py:28` for this purpose
- Scene prompts already name characters by subject (enforced by `scene_prompt_gen`), so character→scene matching is a deterministic alias-scan, not an LLM call
- Recommended storage: per-project `output/<project>/characters/characters.json` with `{id, name, aliases, reference_images, description}`

If user greenlights the feature, start with: data model → manifest loader → `generate_image_openrouter` multi-part content support → `image_ingest` character tagging → GUI characters panel.

## Project recovery patterns

### "All stages complete but no actual output"

1. Read the project's most recent `logs_*.txt` file to find which stage ACTUALLY failed silently (look for ERROR/WARNING lines before "Pipeline complete").
2. Pick the stage that needs re-running from the GUI's "Start From Stage" dropdown.
3. Hit Resume. The reset wipes stale pointers and re-runs from there.
4. If the project has too much broken state to recover cleanly, clone it: the script in the conversation history for `bombbbombiran2 → bombbbombiran3` is reusable — it copies `input/`, `analysis/`, `scenes/` and rewrites `project_state.json` with `stages_completed` truncated and stale video pointers cleared.

### "ComfyUI wasn't enabled but the pipeline marked everything complete"

That's the historical bug; should no longer happen after the silent-skip prevention. If it does happen on a legacy project, use the recovery pattern above.

### "Image gen failed for specific scenes (Gemini safety filter blocks)"

Those scenes will have no `candidate_images/*.png` on disk and `selected_image` unset in state. They'll correctly skip through ia2v_handoff (or become the chain-break points in continuous mode). User has to either regenerate those scenes with a different prompt OR accept the gap.

## Config reference

Most settings are in `config.DEFAULTS` and can be overridden in `user_settings.json`. Current tunables that matter for new Claude sessions:

| Setting | Default | Purpose |
|---|---|---|
| `ollama_model_creative` | `gemma3:27b` | creative_director, timeline_planner, scene_prompt_gen model |
| `ollama_model_fast` | `gemma3:4b` | Quick/batch calls |
| `llm_token_limit` | `8192` | Max output tokens per LLM call |
| `openrouter_enabled` | `False` | Overrides Ollama for text |
| `openrouter_image_enabled` | `False` | Overrides ComfyUI/Z-Image Turbo for keyframes |
| `openrouter_image_model` | `""` | e.g. `google/gemini-2.5-flash-image` |
| `comfyui_host` | `127.0.0.1:8188` | Local ComfyUI endpoint |
| `comfyui_launcher` | `""` | Path to ComfyUI .bat launcher for auto-start |
| `image_candidates_per_scene` | `4` | How many keyframes to generate per scene (local ComfyUI only; OpenRouter always uses 1 to save $$) |
| `image_width` / `image_height` | `1024`/`576` | Keyframe resolution (16:9-ish) |
| `target_fps` | `24` | LTX frame-count math assumes this |
| `crossfade_duration` | `0.3` | Seconds; set to 0 for hard cuts |
| `extend_scene_mode` | `False` | Chain ia2v chunks within each scene |
| `continuous_video_mode` | `False` | One keyframe → entire-song chain |
| `extend_chunk_duration` | `4.0` | Seconds per LTX call in chain modes |
| `log_level` | `INFO` | |

## Working style for this repo

- **User is solo**, running locally, on Windows. Prefer pragmatic fixes over framework purity.
- **Use dedicated tools (Read, Edit, Grep, Glob)**, not bash `cat`/`grep`/`find`. Windows bash is unix-ish but with forward-slash paths and UTF-8 traps — set `PYTHONIOENCODING=utf-8` for inline Python that touches non-ASCII.
- **The user values loud visible logging** — when making destructive state changes (resets, wipes), log what happened with `===== RESET =====` style banners so it's obvious in the GUI log panel.
- **Don't add features beyond what was asked.** This project has enough moving parts. New features go in a separate session unless user explicitly stacks them.
- **When fixing a bug, look for the root cause class.** The silent-skip bug wasn't just one stage — it was a pattern across all of them. Check siblings.
- **GUI changes need `_sync_gui_to_config` wiring.** The pattern is: toggle-handler persists immediately + `_sync_gui_to_config` re-persists right before launching the worker thread. Both.
- **Task tracking**: use TaskCreate/TaskUpdate for multi-step work (3+ discrete steps). Not for trivial tasks.

## What NOT to do

- Don't add negative prompts to the Z-Image Turbo keyframe workflow. They're ignored and waste tokens.
- Don't add error handling that catches and swallows exceptions in stage runners. The loop in `agent.py:235` relies on exceptions propagating to avoid false-complete markings.
- Don't edit `project_state.json` for the user's existing projects without explicit permission. State edits should go through `resume_manager.reset_stage` so progress markers get wiped consistently.
- Don't suggest deleting asset files (candidate images, clips, analysis JSONs) as a recovery step. The "wipe pointers, keep assets" invariant is load-bearing for resume.
- Don't create new stages without thinking about the `_STAGE_RESET_KEYS` mapping. If your new stage writes in-state progress markers, it needs an entry in `resume_manager.py:_STAGE_RESET_KEYS`.
- Don't assume Z-Image Turbo and Gemini are interchangeable. Z-Image Turbo is local/free/negative-prompt-blind. Gemini is API/costs credits/supports multi-image refs. They're on totally different planes for prompting strategy.

## File map

```
music_video_pipeline/
├── CLAUDE.md                 ← you are here
├── __init__.py
├── __main__.py               ← `python -m` entry
├── agent.py                  ← orchestrator
├── audio_analyzer.py         ← librosa features
├── comfyui_client.py         ← ComfyUI HTTP + workflow builders
├── config.py                 ← defaults + settings merge + ffmpeg discovery
├── creative_director.py      ← LLM treatment generation
├── gui.py                    ← tkinter launcher
├── ia2v_handoff.py           ← manifest builder + LTX backend + chain modes
├── ia2v_template.json        ← LTX 2.3 ComfyUI workflow template
├── image_ingest.py           ← keyframe gen + ranking
├── keyframe_template.json    ← Z-Image Turbo ComfyUI workflow template
├── llm_backend.py            ← Ollama + OpenRouter abstraction
├── lyrics_parser.py          ← whisper transcription
├── project_manager.py        ← scaffolding + state I/O
├── render_exporter.py        ← final encode
├── resume_manager.py         ← stage tracking + reset-with-wipe
├── scene_prompt_gen.py       ← Z-Image Turbo-tuned prompt generation
├── timeline_assembler.py     ← ffmpeg concat + audio overlay
├── timeline_planner.py       ← song-structure to scene list
├── user_settings.json        ← user-editable settings
└── output/                   ← per-project folders (gitignored)
    └── <project_name>/
        ├── project_state.json    ← THE state file
        ├── project_config.json
        ├── input/                 ← copied song, lyrics
        ├── analysis/              ← audio_features, creative_treatment, timeline_plan, lyrics
        ├── scenes/
        │   └── scene_NNN/
        │       ├── scene_meta.json
        │       ├── prompt.txt
        │       ├── candidate_images/
        │       ├── selected_images/
        │       ├── ia2v_ready/
        │       ├── ia2v_parts/    ← new: intra-scene chunks in extend mode
        │       └── scene_NNN_clip.mp4
        ├── assembly/
        │   ├── ia2v_manifests.json
        │   └── assembly_manifest.json
        ├── output/
        │   ├── draft_video.mp4
        │   └── <project>_final.mp4
        └── logs_*.txt             ← per-run log files
```
