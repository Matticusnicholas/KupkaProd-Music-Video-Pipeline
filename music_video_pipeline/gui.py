"""
GUI Launcher – Tkinter-based dark-themed interface for the Music Video Pipeline.

Mirrors the KupkaProd GUI pattern: project creation, stage-by-stage execution,
status display, and settings management.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, scrolledtext, ttk
from pathlib import Path
from typing import Any, Dict, Optional

from . import config
from . import project_manager as pm
from . import resume_manager as rm

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Dark theme colours
# ---------------------------------------------------------------------------
BG = "#1e1e1e"
FG = "#d4d4d4"
ACCENT = "#569cd6"
BG_ENTRY = "#2d2d2d"
BG_BUTTON = "#3c3c3c"
FG_DIM = "#808080"
SUCCESS = "#4ec9b0"
WARNING = "#dcdcaa"
ERROR = "#f44747"


# ---------------------------------------------------------------------------
# Main GUI
# ---------------------------------------------------------------------------

class MusicVideoPipelineGUI:
    """Main launcher window."""

    # Sentinel for the start-from dropdown's "use existing resume logic" option
    _STAGE_AUTO = "(auto - next pending stage)"

    def __init__(self):
        self.root = tk.Tk()
        self.root.title("KupkaProd Music Video Pipeline")
        self.root.configure(bg=BG)
        # Fit the window to the screen so it works on <1080p displays. The
        # left settings panel is scrollable (see _build_ui), so a short window
        # never hides controls.
        self.root.update_idletasks()
        screen_h = self.root.winfo_screenheight()
        win_h = min(920, max(480, screen_h - 90))
        self.root.geometry(f"900x{win_h}")
        self.root.minsize(640, 480)

        self._pipeline_thread: Optional[threading.Thread] = None
        self._running = False

        self._build_ui()
        self._load_projects()

    def _build_ui(self):
        # ---- Header ----
        header = tk.Frame(self.root, bg=BG)
        header.pack(fill="x", padx=15, pady=(15, 5))
        tk.Label(header, text="KupkaProd Music Video Pipeline",
                 bg=BG, fg=ACCENT, font=("Segoe UI", 16, "bold")).pack(anchor="w")
        tk.Label(header, text="AI-assisted music video production",
                 bg=BG, fg=FG_DIM, font=("Segoe UI", 10)).pack(anchor="w")

        # ---- Main content ----
        content = tk.Frame(self.root, bg=BG)
        content.pack(fill="both", expand=True, padx=15, pady=5)

        # Left panel: project settings — wrapped in a scrollable canvas so the
        # full settings stack is reachable on low-resolution screens (the panel
        # is taller than 1080p once every option is shown).
        left_outer = tk.Frame(content, bg=BG)
        left_outer.pack(side="left", fill="both", expand=True, padx=(0, 5))
        left_canvas = tk.Canvas(left_outer, bg=BG, highlightthickness=0, width=420)
        left_scroll = ttk.Scrollbar(left_outer, orient="vertical",
                                    command=left_canvas.yview)
        left_canvas.configure(yscrollcommand=left_scroll.set)
        left_scroll.pack(side="right", fill="y")
        left_canvas.pack(side="left", fill="both", expand=True)

        # `left` stays the inner frame, so all the existing controls below are
        # unchanged — they just live inside the scrollable canvas now.
        left = tk.Frame(left_canvas, bg=BG)
        left_canvas.create_window((0, 0), window=left, anchor="nw", tags="left")

        def _sync_scrollregion(_e=None):
            left_canvas.configure(scrollregion=left_canvas.bbox("all"))
        left.bind("<Configure>", _sync_scrollregion)
        # Make the inner frame track the canvas width so children fill across.
        left_canvas.bind("<Configure>",
                         lambda e: left_canvas.itemconfigure("left", width=e.width))

        # Mouse wheel scrolls the settings only while the pointer is over them,
        # so the log panel on the right keeps its own wheel behaviour.
        def _on_wheel(e):
            left_canvas.yview_scroll(int(-1 * (e.delta / 120)), "units")
        left_canvas.bind("<Enter>",
                        lambda _e: left_canvas.bind_all("<MouseWheel>", _on_wheel))
        left_canvas.bind("<Leave>",
                        lambda _e: left_canvas.unbind_all("<MouseWheel>"))
        self._left_canvas = left_canvas

        # Project name
        self._add_label(left, "Project Name")
        self.project_name = tk.Entry(left, bg=BG_ENTRY, fg=FG, insertbackground=FG,
                                      font=("Consolas", 11))
        self.project_name.pack(fill="x", pady=(0, 8))

        # Song file
        song_frame = tk.Frame(left, bg=BG)
        song_frame.pack(fill="x", pady=(0, 8))
        self._add_label(song_frame, "Song File")
        row = tk.Frame(song_frame, bg=BG)
        row.pack(fill="x")
        self.song_path = tk.Entry(row, bg=BG_ENTRY, fg=FG, insertbackground=FG,
                                   font=("Consolas", 10))
        self.song_path.pack(side="left", fill="x", expand=True)
        tk.Button(row, text="Browse", bg=BG_BUTTON, fg=FG,
                  command=self._browse_song).pack(side="right", padx=(5, 0))

        # Lyrics file (optional)
        lyrics_frame = tk.Frame(left, bg=BG)
        lyrics_frame.pack(fill="x", pady=(0, 8))
        self._add_label(lyrics_frame, "Lyrics File (optional)")
        row = tk.Frame(lyrics_frame, bg=BG)
        row.pack(fill="x")
        self.lyrics_path = tk.Entry(row, bg=BG_ENTRY, fg=FG, insertbackground=FG,
                                     font=("Consolas", 10))
        self.lyrics_path.pack(side="left", fill="x", expand=True)
        tk.Button(row, text="Browse", bg=BG_BUTTON, fg=FG,
                  command=self._browse_lyrics).pack(side="right", padx=(5, 0))

        # Mode selector
        self._add_label(left, "Mode")
        self.mode_var = tk.StringVar(value="blank")
        mode_frame = tk.Frame(left, bg=BG)
        mode_frame.pack(fill="x", pady=(0, 8))
        for val, label in [("blank", "Blank Prompt"), ("guided", "Guided"), ("directed", "Directed")]:
            tk.Radiobutton(mode_frame, text=label, variable=self.mode_var, value=val,
                          bg=BG, fg=FG, selectcolor=BG_ENTRY, activebackground=BG,
                          activeforeground=ACCENT).pack(side="left", padx=(0, 15))

        # Style guidance
        self._add_label(left, "Style Guidance (for guided/directed mode)")
        self.style_entry = tk.Entry(left, bg=BG_ENTRY, fg=FG, insertbackground=FG,
                                     font=("Consolas", 10))
        self.style_entry.pack(fill="x", pady=(0, 8))
        self.style_entry.insert(0, "e.g. dark futuristic, VHS nostalgia, dreamlike romance")

        # Creative prompt
        self._add_label(left, "Creative Direction (for directed mode)")
        self.prompt_text = scrolledtext.ScrolledText(left, height=4, bg=BG_ENTRY, fg=FG,
                                                      insertbackground=FG, font=("Consolas", 10))
        self.prompt_text.pack(fill="x", pady=(0, 8))

        # Options
        opt_frame = tk.Frame(left, bg=BG)
        opt_frame.pack(fill="x", pady=(0, 8))
        self.lazy_var = tk.BooleanVar(value=False)
        tk.Checkbutton(opt_frame, text="Lazy mode (auto-select)", variable=self.lazy_var,
                       bg=BG, fg=FG, selectcolor=BG_ENTRY,
                       activebackground=BG).pack(side="left")
        self.comfyui_var = tk.BooleanVar(value=False)
        tk.Checkbutton(opt_frame, text="Use ComfyUI", variable=self.comfyui_var,
                       bg=BG, fg=FG, selectcolor=BG_ENTRY,
                       activebackground=BG).pack(side="left", padx=(15, 0))

        # Clip extension modes (save image-gen credits + longer contiguous motion)
        ext_frame = tk.Frame(left, bg=BG)
        ext_frame.pack(fill="x", pady=(0, 4))
        self.extend_scene_var = tk.BooleanVar(
            value=bool(config.get("extend_scene_mode", False))
        )
        tk.Checkbutton(ext_frame, text="Extend Scene (chain chunks)",
                       variable=self.extend_scene_var,
                       bg=BG, fg=FG, selectcolor=BG_ENTRY, activebackground=BG,
                       command=self._on_extend_mode_toggle).pack(side="left")
        self.continuous_var = tk.BooleanVar(
            value=bool(config.get("continuous_video_mode", False))
        )
        tk.Checkbutton(ext_frame, text="Continuous Video (1 keyframe total)",
                       variable=self.continuous_var,
                       bg=BG, fg=FG, selectcolor=BG_ENTRY, activebackground=BG,
                       command=self._on_extend_mode_toggle).pack(side="left", padx=(15, 0))

        chunk_frame = tk.Frame(left, bg=BG)
        chunk_frame.pack(fill="x", pady=(0, 8))
        tk.Label(chunk_frame, text="Chunk duration (s):",
                 bg=BG, fg=FG_DIM, font=("Segoe UI", 9)).pack(side="left")
        self.chunk_dur_var = tk.DoubleVar(
            value=float(config.get("extend_chunk_duration", 4.0))
        )
        tk.Spinbox(chunk_frame, from_=2.0, to=10.0, increment=0.5,
                   textvariable=self.chunk_dur_var, width=6,
                   bg=BG_ENTRY, fg=FG, insertbackground=FG,
                   buttonbackground=BG_BUTTON).pack(side="left", padx=(6, 0))
        tk.Label(chunk_frame,
                 text="(seconds per LTX call when chaining — 4s is a safe default)",
                 bg=BG, fg=FG_DIM, font=("Segoe UI", 8)).pack(side="left", padx=(8, 0))

        # Flux 2 keyframes with character references
        flux2_frame = tk.Frame(left, bg=BG)
        flux2_frame.pack(fill="x", pady=(0, 4))
        self.flux2_var = tk.BooleanVar(
            value=bool(config.get("use_flux2_keyframes", False))
        )
        tk.Checkbutton(flux2_frame, text="Use Flux 2 keyframes (character references)",
                       variable=self.flux2_var,
                       bg=BG, fg=FG, selectcolor=BG_ENTRY, activebackground=BG,
                       command=self._on_flux2_toggle).pack(side="left")
        tk.Label(left,
                 text="(Runs character_setup → generates 3 reference portraits per character "
                      "via Z-Image Turbo or OpenRouter, then feeds them into Flux 2 via "
                      "chained ReferenceLatent nodes for every scene's keyframe.)",
                 bg=BG, fg=FG_DIM, font=("Segoe UI", 8), wraplength=380,
                 justify="left").pack(anchor="w", pady=(0, 8))

        # Flux.1 Kontext keyframes — faster (12B) sibling of Flux 2 (32B)
        kontext_frame = tk.Frame(left, bg=BG)
        kontext_frame.pack(fill="x", pady=(0, 4))
        self.kontext_var = tk.BooleanVar(
            value=bool(config.get("use_flux_kontext_keyframes", False))
        )
        tk.Checkbutton(kontext_frame,
                       text="Use Flux.1 Kontext keyframes (faster, character references)",
                       variable=self.kontext_var,
                       bg=BG, fg=FG, selectcolor=BG_ENTRY, activebackground=BG,
                       command=self._on_kontext_toggle).pack(side="left")
        tk.Label(left,
                 text="(Same character-reference machinery as Flux 2 but on the 12B Kontext "
                      "model — roughly 2-3x faster keyframes. If both are ticked, Kontext wins. "
                      "Needs flux1-kontext-dev (unet), t5xxl + clip_l (clip), ae.safetensors (vae).)",
                 bg=BG, fg=FG_DIM, font=("Segoe UI", 8), wraplength=380,
                 justify="left").pack(anchor="w", pady=(0, 8))

        # Token limit slider
        self._add_label(left, "LLM Max Output Tokens")
        token_frame = tk.Frame(left, bg=BG)
        token_frame.pack(fill="x", pady=(0, 8))
        self.token_var = tk.IntVar(value=config.get("llm_token_limit", 8192))
        self.token_label = tk.Label(token_frame, text=str(self.token_var.get()),
                                     bg=BG, fg=ACCENT, font=("Consolas", 11, "bold"), width=7)
        self.token_label.pack(side="right")
        self.token_slider = tk.Scale(
            token_frame, from_=1024, to=131072, orient="horizontal",
            variable=self.token_var, bg=BG, fg=FG, troughcolor=BG_ENTRY,
            highlightbackground=BG, activebackground=ACCENT,
            showvalue=False, resolution=1024,
            command=self._on_token_slide,
        )
        self.token_slider.pack(side="left", fill="x", expand=True)

        # ---- OpenRouter LLM ----
        or_sep = tk.Frame(left, bg=FG_DIM, height=1)
        or_sep.pack(fill="x", pady=(8, 4))
        self._add_label(left, "OpenRouter API (overrides local LLM for text calls)")

        self.or_enabled_var = tk.BooleanVar(value=config.get("openrouter_enabled", False))
        tk.Checkbutton(left, text="Enable OpenRouter", variable=self.or_enabled_var,
                       bg=BG, fg=FG, selectcolor=BG_ENTRY, activebackground=BG,
                       command=self._on_or_text_toggle).pack(anchor="w")

        # API key
        self._add_label(left, "API Key")
        key_frame = tk.Frame(left, bg=BG)
        key_frame.pack(fill="x", pady=(0, 4))
        self.or_key_entry = tk.Entry(key_frame, bg=BG_ENTRY, fg=FG, insertbackground=FG,
                                      font=("Consolas", 10), show="*")
        self.or_key_entry.pack(side="left", fill="x", expand=True)
        self._or_show_var = tk.BooleanVar(value=False)
        tk.Checkbutton(key_frame, text="Show", variable=self._or_show_var,
                       bg=BG, fg=FG_DIM, selectcolor=BG_ENTRY, activebackground=BG,
                       command=self._toggle_key_visibility).pack(side="right", padx=(4, 0))
        saved_key = config.get("openrouter_api_key", "")
        if saved_key:
            self.or_key_entry.insert(0, saved_key)

        # Model selector
        self._add_label(left, "Model")
        model_frame = tk.Frame(left, bg=BG)
        model_frame.pack(fill="x", pady=(0, 4))
        self.or_model_var = tk.StringVar(value=config.get("openrouter_model", ""))
        self.or_model_combo = ttk.Combobox(model_frame, textvariable=self.or_model_var,
                                            font=("Consolas", 10), state="readonly")
        self.or_model_combo.pack(side="left", fill="x", expand=True)
        self.or_fetch_btn = tk.Button(model_frame, text="Fetch Models", bg=BG_BUTTON, fg=FG,
                                       command=self._fetch_or_models)
        self.or_fetch_btn.pack(side="right", padx=(5, 0))
        self.or_save_btn = tk.Button(model_frame, text="Save", bg=ACCENT, fg="white",
                                      command=self._save_or_settings)
        self.or_save_btn.pack(side="right", padx=(5, 0))

        # Model search filter
        search_frame = tk.Frame(left, bg=BG)
        search_frame.pack(fill="x", pady=(0, 8))
        self._add_label(search_frame, "Filter models")
        self.or_filter_entry = tk.Entry(search_frame, bg=BG_ENTRY, fg=FG, insertbackground=FG,
                                         font=("Consolas", 10))
        self.or_filter_entry.pack(fill="x")
        self.or_filter_entry.bind("<KeyRelease>", self._filter_or_models)
        self._or_all_models: list = []  # cached full model list

        # ---- OpenRouter Image API ----
        img_sep = tk.Frame(left, bg=FG_DIM, height=1)
        img_sep.pack(fill="x", pady=(6, 4))
        self._add_label(left, "OpenRouter Image API (overrides ComfyUI for keyframes)")

        self.or_img_enabled_var = tk.BooleanVar(value=config.get("openrouter_image_enabled", False))
        tk.Checkbutton(left, text="Enable OpenRouter Image (1 candidate/scene — saves $$)",
                       variable=self.or_img_enabled_var,
                       bg=BG, fg=FG, selectcolor=BG_ENTRY, activebackground=BG,
                       command=self._on_or_image_toggle).pack(anchor="w")

        # Image model selector
        self._add_label(left, "Image Model")
        img_model_frame = tk.Frame(left, bg=BG)
        img_model_frame.pack(fill="x", pady=(0, 4))
        self.or_img_model_var = tk.StringVar(value=config.get("openrouter_image_model", ""))
        self.or_img_model_combo = ttk.Combobox(img_model_frame, textvariable=self.or_img_model_var,
                                                 font=("Consolas", 10), state="readonly")
        self.or_img_model_combo.pack(side="left", fill="x", expand=True)
        self.or_img_save_btn = tk.Button(img_model_frame, text="Save", bg=ACCENT, fg="white",
                                          command=self._save_or_image_settings)
        self.or_img_save_btn.pack(side="right", padx=(5, 0))

        # Image model filter
        img_search_frame = tk.Frame(left, bg=BG)
        img_search_frame.pack(fill="x", pady=(0, 8))
        self._add_label(img_search_frame, "Filter image models (e.g. flux, gemini, dall-e)")
        self.or_img_filter_entry = tk.Entry(img_search_frame, bg=BG_ENTRY, fg=FG, insertbackground=FG,
                                             font=("Consolas", 10))
        self.or_img_filter_entry.pack(fill="x")
        self.or_img_filter_entry.bind("<KeyRelease>", self._filter_or_image_models)

        # Start-from-stage dropdown (resume override)
        self._add_label(left, "Start From Stage (Resume override)")
        self.start_from_var = tk.StringVar(value=self._STAGE_AUTO)
        stage_options = [self._STAGE_AUTO] + [
            f"{i}. {s}" for i, s in enumerate(config.STAGES)
        ]
        self.start_from_combo = ttk.Combobox(
            left, textvariable=self.start_from_var,
            values=stage_options, font=("Consolas", 10), state="readonly",
        )
        self.start_from_combo.pack(fill="x", pady=(0, 4))
        tk.Label(left,
                 text="(Pick a stage to re-run from there. Downstream stages will re-run too. "
                      "Earlier completed stages are kept.)",
                 bg=BG, fg=FG_DIM, font=("Segoe UI", 8), wraplength=380, justify="left"
                 ).pack(anchor="w", pady=(0, 6))

        # Buttons
        btn_frame = tk.Frame(left, bg=BG)
        btn_frame.pack(fill="x", pady=(5, 0))
        self.start_btn = tk.Button(btn_frame, text="Start Pipeline", bg=ACCENT, fg="white",
                                    font=("Segoe UI", 11, "bold"), command=self._start_pipeline)
        self.start_btn.pack(side="left", fill="x", expand=True, padx=(0, 5))
        self.resume_btn = tk.Button(btn_frame, text="Resume", bg=BG_BUTTON, fg=FG,
                                     font=("Segoe UI", 11), command=self._resume_pipeline)
        self.resume_btn.pack(side="left", fill="x", expand=True)

        # Right panel: status + log
        right = tk.Frame(content, bg=BG, width=400)
        right.pack(side="right", fill="both", expand=True, padx=(5, 0))

        # Existing projects
        self._add_label(right, "Existing Projects")
        self.projects_list = tk.Listbox(right, bg=BG_ENTRY, fg=FG, height=5,
                                         font=("Consolas", 10), selectbackground=ACCENT)
        self.projects_list.pack(fill="x", pady=(0, 8))
        self.projects_list.bind("<<ListboxSelect>>", self._on_project_select)

        # Status
        self._add_label(right, "Pipeline Status")
        self.status_text = scrolledtext.ScrolledText(right, height=8, bg=BG_ENTRY, fg=FG,
                                                      font=("Consolas", 9), state="disabled")
        self.status_text.pack(fill="x", pady=(0, 8))

        # Log output
        self._add_label(right, "Log")
        self.log_text = scrolledtext.ScrolledText(right, bg=BG_ENTRY, fg=FG,
                                                   font=("Consolas", 9), state="disabled")
        self.log_text.pack(fill="both", expand=True)

        # Set up log handler to write to GUI
        self._setup_gui_logging()

    def _add_label(self, parent, text):
        tk.Label(parent, text=text, bg=BG, fg=FG_DIM,
                 font=("Segoe UI", 9)).pack(anchor="w", pady=(4, 2))

    def _browse_song(self):
        path = filedialog.askopenfilename(
            title="Select Song",
            filetypes=[("Audio", "*.wav *.mp3 *.flac *.ogg *.m4a"), ("All", "*.*")],
        )
        if path:
            self.song_path.delete(0, tk.END)
            self.song_path.insert(0, path)

    def _browse_lyrics(self):
        path = filedialog.askopenfilename(
            title="Select Lyrics",
            filetypes=[("Text", "*.txt *.lrc"), ("All", "*.*")],
        )
        if path:
            self.lyrics_path.delete(0, tk.END)
            self.lyrics_path.insert(0, path)

    def _load_projects(self):
        self.projects_list.delete(0, tk.END)
        for name in pm.list_projects():
            self.projects_list.insert(tk.END, name)

    def _on_project_select(self, event):
        sel = self.projects_list.curselection()
        if sel:
            name = self.projects_list.get(sel[0])
            self.project_name.delete(0, tk.END)
            self.project_name.insert(0, name)
            try:
                state = pm.load_project(name)
                self._update_status(state)
            except Exception:
                pass

    def _update_status(self, state: Dict[str, Any]):
        text = rm.print_status(state)
        self.status_text.configure(state="normal")
        self.status_text.delete("1.0", tk.END)
        self.status_text.insert("1.0", text)
        self.status_text.configure(state="disabled")

    def _append_log(self, msg: str):
        self.log_text.configure(state="normal")
        self.log_text.insert(tk.END, msg + "\n")
        self.log_text.see(tk.END)
        self.log_text.configure(state="disabled")

    # ------------------------------------------------------------------
    # OpenRouter helpers
    # ------------------------------------------------------------------

    def _toggle_key_visibility(self):
        self.or_key_entry.configure(show="" if self._or_show_var.get() else "*")

    def _on_token_slide(self, value=None):
        val = self.token_var.get()
        self.token_label.configure(text=str(val))
        config.set("llm_token_limit", val)
        config.save_settings()

    def _sync_gui_to_config(self):
        """
        Push all GUI widget state into config and persist to disk.

        Called right before launching the pipeline so that what the user sees
        on screen is exactly what runs — no hidden dependency on Save buttons.
        """
        key = self.or_key_entry.get().strip()
        text_model = self.or_model_var.get().strip()
        img_model = self.or_img_model_var.get().strip()

        config.set("openrouter_api_key", key)
        config.set("openrouter_enabled", bool(self.or_enabled_var.get() and key and text_model))
        config.set("openrouter_model", text_model)
        config.set("openrouter_image_enabled", bool(self.or_img_enabled_var.get() and key and img_model))
        config.set("openrouter_image_model", img_model)
        config.set("llm_token_limit", int(self.token_var.get()))
        # Clip extension modes
        config.set("extend_scene_mode", bool(self.extend_scene_var.get()))
        config.set("continuous_video_mode", bool(self.continuous_var.get()))
        try:
            config.set("extend_chunk_duration", float(self.chunk_dur_var.get()))
        except Exception:
            config.set("extend_chunk_duration", 4.0)
        # Flux 2 keyframes with character references
        config.set("use_flux2_keyframes", bool(self.flux2_var.get()))
        config.set("use_flux_kontext_keyframes", bool(self.kontext_var.get()))
        config.save_settings()

    def _on_extend_mode_toggle(self):
        """Persist extend/continuous flags immediately and log what'll happen."""
        extend = bool(self.extend_scene_var.get())
        cont = bool(self.continuous_var.get())
        config.set("extend_scene_mode", extend)
        config.set("continuous_video_mode", cont)
        config.save_settings()
        if cont:
            self._append_log(
                "[Extend] Continuous Video mode ON — only scene 1 will get a "
                "keyframe; every later scene chains from the previous clip's "
                "last frame. Huge image-gen savings."
            )
        if extend:
            self._append_log(
                f"[Extend] Extend Scene mode ON — each scene will be chunked "
                f"into {self.chunk_dur_var.get():.1f}s LTX calls and stitched."
            )
        if not cont and not extend:
            self._append_log("[Extend] Both chain modes OFF — standard per-scene generation.")

    def _on_flux2_toggle(self):
        """Persist the Flux 2 flag immediately and log what'll happen."""
        flux2 = bool(self.flux2_var.get())
        config.set("use_flux2_keyframes", flux2)
        config.save_settings()
        if flux2:
            self._append_log(
                "[Flux2] Flux 2 keyframes ON — the pipeline will run "
                "character_setup (extract cast from treatment + generate "
                "reference portraits), then use those references via "
                "chained ReferenceLatent nodes for every scene's keyframe. "
                "Requires ComfyUI with Flux 2 models installed "
                "(flux2-dev-Q6_K.gguf, mistral_3_small_flux2_bf16, flux2-vae)."
            )
        else:
            self._append_log("[Flux2] Flux 2 keyframes OFF — default image "
                             "backend (Z-Image Turbo or OpenRouter) will be used.")

    def _on_kontext_toggle(self):
        """Persist the Flux.1 Kontext flag immediately and log what'll happen."""
        kontext = bool(self.kontext_var.get())
        config.set("use_flux_kontext_keyframes", kontext)
        config.save_settings()
        if kontext:
            self._append_log(
                "[Kontext] Flux.1 Kontext keyframes ON — runs character_setup "
                "(extract cast + generate reference portraits), then uses those "
                "references via chained ReferenceLatent nodes on the 12B Kontext "
                "model (~2-3x faster than Flux 2). If 'Use Flux 2 keyframes' is "
                "also ticked, Kontext takes precedence. Requires ComfyUI models: "
                "flux1-kontext-dev-Q4_K_M.gguf (unet), t5xxl_fp8_e4m3fn + clip_l "
                "(clip), ae.safetensors (vae)."
            )
        else:
            self._append_log("[Kontext] Flux.1 Kontext keyframes OFF — default "
                             "image backend (or Flux 2 if ticked) will be used.")

    def _on_or_text_toggle(self):
        """Persist the OpenRouter text-API enabled flag the moment it's toggled."""
        enabled = self.or_enabled_var.get()
        config.set("openrouter_enabled", enabled)
        config.save_settings()
        self._append_log(f"[OpenRouter] Text API enabled={enabled}")

    def _on_or_image_toggle(self):
        """Persist the OpenRouter image-API enabled flag the moment it's toggled."""
        enabled = self.or_img_enabled_var.get()
        config.set("openrouter_image_enabled", enabled)
        config.save_settings()
        self._append_log(f"[OpenRouter] Image API enabled={enabled} "
                         f"(overrides ComfyUI for keyframes)")

    def _fetch_or_models(self):
        """Fetch all available models from OpenRouter API."""
        key = self.or_key_entry.get().strip()
        if not key:
            messagebox.showwarning("Missing", "Enter your OpenRouter API key first")
            return

        self.or_fetch_btn.configure(state="disabled", text="Fetching...")
        self.root.update_idletasks()

        def _do_fetch():
            try:
                import requests
                headers = {"Authorization": f"Bearer {key}"}
                r = requests.get("https://openrouter.ai/api/v1/models", headers=headers, timeout=30)
                r.raise_for_status()
                data = r.json()
                models = data.get("data", [])
                # Extract model IDs and sort alphabetically
                model_ids = sorted([m["id"] for m in models if m.get("id")])
                self.root.after(0, self._populate_or_models, model_ids)
            except Exception as exc:
                self.root.after(0, lambda: messagebox.showerror("Error", f"Failed to fetch models:\n{exc}"))
                self.root.after(0, lambda: self.or_fetch_btn.configure(state="normal", text="Fetch Models"))

        threading.Thread(target=_do_fetch, daemon=True).start()

    def _populate_or_models(self, model_ids: list):
        """Populate both text and image model dropdowns with fetched models."""
        self._or_all_models = model_ids
        self.or_model_combo["values"] = model_ids
        self.or_img_model_combo["values"] = model_ids
        self.or_fetch_btn.configure(state="normal", text=f"Fetch Models ({len(model_ids)})")
        # Try to preserve current selections
        current = self.or_model_var.get()
        if current and current in model_ids:
            self.or_model_var.set(current)
        current_img = self.or_img_model_var.get()
        if current_img and current_img in model_ids:
            self.or_img_model_var.set(current_img)
        self._append_log(f"[OpenRouter] Fetched {len(model_ids)} models")

    def _filter_or_models(self, event=None):
        """Filter the text model dropdown by search text."""
        query = self.or_filter_entry.get().strip().lower()
        if not self._or_all_models:
            return
        if not query:
            self.or_model_combo["values"] = self._or_all_models
        else:
            filtered = [m for m in self._or_all_models if query in m.lower()]
            self.or_model_combo["values"] = filtered

    def _filter_or_image_models(self, event=None):
        """Filter the image model dropdown by search text."""
        query = self.or_img_filter_entry.get().strip().lower()
        if not self._or_all_models:
            return
        if not query:
            self.or_img_model_combo["values"] = self._or_all_models
        else:
            filtered = [m for m in self._or_all_models if query in m.lower()]
            self.or_img_model_combo["values"] = filtered

    def _save_or_image_settings(self):
        """Save OpenRouter image API settings."""
        model = self.or_img_model_var.get().strip()
        enabled = self.or_img_enabled_var.get()
        key = self.or_key_entry.get().strip()

        if enabled and not key:
            messagebox.showwarning("Missing", "Enter an API key (top field) to enable image API")
            return
        if enabled and not model:
            messagebox.showwarning("Missing", "Select an image model to enable image API")
            return

        # Reuse the same API key as text
        if key:
            config.set("openrouter_api_key", key)
        config.set("openrouter_image_enabled", enabled)
        config.set("openrouter_image_model", model)
        config.save_settings()
        self._append_log(f"[OpenRouter Image] Saved: enabled={enabled}, model={model}")
        messagebox.showinfo("Saved", "OpenRouter image settings saved")

    def _save_or_settings(self):
        """Save OpenRouter settings to user_settings.json."""
        key = self.or_key_entry.get().strip()
        model = self.or_model_var.get().strip()
        enabled = self.or_enabled_var.get()

        if enabled and not key:
            messagebox.showwarning("Missing", "Enter an API key to enable OpenRouter")
            return
        if enabled and not model:
            messagebox.showwarning("Missing", "Select a model to enable OpenRouter")
            return

        config.set("openrouter_enabled", enabled)
        config.set("openrouter_api_key", key)
        config.set("openrouter_model", model)
        config.save_settings()
        self._append_log(f"[OpenRouter] Settings saved: enabled={enabled}, model={model}")
        messagebox.showinfo("Saved", "OpenRouter settings saved")

    def _setup_gui_logging(self):
        """Add a logging handler that writes to the GUI log panel."""
        class GUIHandler(logging.Handler):
            def __init__(self, gui):
                super().__init__()
                self.gui = gui

            def emit(self, record):
                msg = self.format(record)
                try:
                    self.gui.root.after(0, self.gui._append_log, msg)
                except Exception:
                    pass

        handler = GUIHandler(self)
        handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s",
                                                datefmt="%H:%M:%S"))
        logging.getLogger("music_video_pipeline").addHandler(handler)

    def _start_pipeline(self):
        name = self.project_name.get().strip()
        song = self.song_path.get().strip()
        if not name:
            messagebox.showwarning("Missing", "Enter a project name")
            return
        if not song:
            messagebox.showwarning("Missing", "Select a song file")
            return

        lyrics = self.lyrics_path.get().strip() or None
        style = self.style_entry.get().strip() or None
        prompt = self.prompt_text.get("1.0", tk.END).strip() or None

        self._run_in_thread(
            project_name=name,
            song_path=song,
            lyrics_path=lyrics,
            user_prompt=prompt,
            style_guidance=style,
            resume=False,
        )

    def _resume_pipeline(self):
        name = self.project_name.get().strip()
        if not name:
            messagebox.showwarning("Missing", "Enter a project name")
            return

        # Always load the project first so we can validate state and (optionally)
        # apply a reset before kicking off the worker thread.
        try:
            state = pm.load_project(name)
        except Exception as exc:
            messagebox.showerror("Error", f"Failed to load project '{name}':\n{exc}")
            return

        choice = self.start_from_var.get().strip()
        picked_stage = None
        if choice and choice != self._STAGE_AUTO:
            # Format is "<index>. <stage_name>" – split off the index
            picked_stage = choice.split(". ", 1)[-1].strip()
            if picked_stage not in config.STAGES:
                messagebox.showwarning("Bad stage", f"Unknown stage: {picked_stage}")
                return

        # Pre-flight validation: if nothing would run, the user probably clicked
        # Resume by mistake without picking a Start From Stage. Tell them loudly
        # instead of silently no-op-ing.
        if not picked_stage:
            remaining = [s for s in config.STAGES
                         if s not in state.get("stages_completed", [])]
            if not remaining:
                messagebox.showwarning(
                    "Nothing to resume",
                    "All stages are marked complete in this project's state.\n\n"
                    "If the actual outputs are missing (e.g. you forgot to enable "
                    "ComfyUI on a previous run), pick a stage from the "
                    "'Start From Stage' dropdown and click Resume again to "
                    "re-run from that stage onwards."
                )
                return

        # If the user picked a specific stage to start from, reset that stage
        # (and everything downstream) BEFORE we kick off the worker thread.
        # rm.reset_from() un-marks those stages so the resume logic re-runs them.
        if picked_stage:
            self._append_log("=" * 50)
            self._append_log(f"[Resume] RESETTING stages from '{picked_stage}' onwards")
            rm.reset_from(state, picked_stage)
            self._update_status(state)
            remaining = [s for s in config.STAGES
                         if s not in state.get("stages_completed", [])]
            self._append_log(f"[Resume] Will re-run: {', '.join(remaining)}")
            self._append_log("=" * 50)

        self._run_in_thread(project_name=name, resume=True)

    def _run_in_thread(self, **kwargs):
        if self._running:
            messagebox.showinfo("Busy", "Pipeline is already running")
            return

        # Sync all GUI state into config + disk BEFORE launching the worker.
        # agent.run() calls config.load_settings() which re-reads from disk,
        # so any unsaved checkbox/dropdown change would otherwise be lost.
        self._sync_gui_to_config()

        self._running = True
        self.start_btn.configure(state="disabled")
        self.resume_btn.configure(state="disabled")

        kwargs["lazy"] = self.lazy_var.get()
        kwargs["use_comfyui"] = self.comfyui_var.get()

        # Log the backend routing so the user can confirm what'll happen
        use_or_img = (self.or_img_enabled_var.get()
                      and self.or_key_entry.get().strip()
                      and self.or_img_model_var.get().strip())
        img_backend = "OpenRouter Image API" if use_or_img else (
            "ComfyUI (Z-Image Turbo)" if kwargs["use_comfyui"] else "none (manual import)"
        )
        vid_backend = "ComfyUI (LTX 2.3 ia2v)" if kwargs["use_comfyui"] else "handoff only (no execution)"
        self._append_log(f"[Pipeline] Image backend: {img_backend}")
        self._append_log(f"[Pipeline] Video backend: {vid_backend}")
        if self.continuous_var.get():
            self._append_log(f"[Pipeline] Continuous Video mode ON — 1 keyframe "
                             f"total, {self.chunk_dur_var.get():.1f}s chunks")
        elif self.extend_scene_var.get():
            self._append_log(f"[Pipeline] Extend Scene mode ON — scenes chunked "
                             f"into {self.chunk_dur_var.get():.1f}s LTX calls")

        def worker():
            try:
                from . import agent
                state = agent.run(**kwargs)
                self.root.after(0, self._on_complete, state)
            except Exception as exc:
                self.root.after(0, self._on_error, str(exc))

        self._pipeline_thread = threading.Thread(target=worker, daemon=True)
        self._pipeline_thread.start()

    def _on_complete(self, state):
        self._running = False
        self.start_btn.configure(state="normal")
        self.resume_btn.configure(state="normal")
        self._update_status(state)
        self._load_projects()
        messagebox.showinfo("Done", "Pipeline complete!")

    def _on_error(self, error):
        self._running = False
        self.start_btn.configure(state="normal")
        self.resume_btn.configure(state="normal")
        messagebox.showerror("Error", f"Pipeline failed:\n{error}")

    def run(self):
        self.root.mainloop()


# ---------------------------------------------------------------------------
# Launch function
# ---------------------------------------------------------------------------

def launch():
    """Launch the GUI."""
    config.load_settings()
    app = MusicVideoPipelineGUI()
    app.run()
