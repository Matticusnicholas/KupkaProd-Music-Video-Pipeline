"""
KupkaProd Music Video Pipeline
===============================
AI-assisted music video production system.
Descendant of the KupkaProd Cinema Pipeline, redesigned so the song itself
directs the visual plan.

Modules
-------
config          – centralised settings and defaults
llm_backend     – unified LLM interface (Ollama / OpenRouter)
project_manager – project creation, state, resume
audio_analyzer  – BPM, beats, sections, energy, mood
lyrics_parser   – lyric structure, imagery, motifs
creative_director – autonomous treatment selection
timeline_planner – song → timed scene sequence
scene_prompt_gen – per-scene visual directives
image_ingest    – batch image import + vision ranking
ia2v_handoff    – adapter layer for image-to-video backends
timeline_assembler – clip placement + master audio dub
render_exporter – final export + manifests
resume_manager  – stage-level checkpoint logic
agent           – main orchestrator + CLI
gui             – Tkinter launcher
"""

__version__ = "0.1.0"
