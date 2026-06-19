"""
Film School RAG — retrieval-augmented generation for cinematography knowledge.

Embeds ``film_school.md`` into a local ChromaDB collection using
``all-MiniLM-L6-v2`` (384-dim sentence embeddings). At generation time,
callers pass a scene-context query string and get back the top-K most
relevant chunks (~200-400 tokens each) formatted as a single block ready
for system-prompt injection.

The DB auto-rebuilds when ``film_school.md`` changes (detected via SHA-256
hash of the file contents vs a stored marker in the collection metadata).

Usage from other pipeline modules::

    from .film_knowledge.rag import retrieve_film_context

    context_block = retrieve_film_context(
        "high energy chorus, fast cuts, close-up performance, neon lighting",
        top_k=5,
    )
    # context_block is a formatted string ready to append to a system prompt
"""

from __future__ import annotations

import hashlib
import logging
import re
from pathlib import Path
from typing import List, Optional

log = logging.getLogger(__name__)

_KNOWLEDGE_DIR = Path(__file__).resolve().parent
_MD_PATH = _KNOWLEDGE_DIR / "film_school.md"
_DB_DIR = _KNOWLEDGE_DIR / "chroma_db"
_COLLECTION_NAME = "film_school"

# Lazy-loaded singletons — expensive imports only on first call
_model = None
_collection = None
_db_hash: Optional[str] = None


# ---------------------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------------------

def _chunk_markdown(text: str) -> List[dict]:
    """
    Split the markdown into self-contained chunks by ``###`` headers.

    Each chunk is a dict with ``header`` (the ### title), ``section``
    (the parent ## title), and ``body`` (the text). Chunks that are
    too short (<50 chars) are folded into the previous chunk.
    """
    chunks: List[dict] = []
    current_section = ""
    current_header = ""
    current_body_lines: List[str] = []

    def _flush():
        body = "\n".join(current_body_lines).strip()
        if body and len(body) >= 50:
            chunks.append({
                "section": current_section,
                "header": current_header,
                "body": body,
            })
        elif body and chunks:
            # Too short — fold into previous chunk
            chunks[-1]["body"] += "\n\n" + body

    for line in text.splitlines():
        if line.startswith("## ") and not line.startswith("### "):
            _flush()
            current_section = line.lstrip("# ").strip()
            current_header = current_section
            current_body_lines = []
        elif line.startswith("### "):
            _flush()
            current_header = line.lstrip("# ").strip()
            current_body_lines = [line]
        else:
            current_body_lines.append(line)

    _flush()
    return chunks


# ---------------------------------------------------------------------------
# DB lifecycle
# ---------------------------------------------------------------------------

def _file_hash() -> str:
    if not _MD_PATH.exists():
        return ""
    return hashlib.sha256(_MD_PATH.read_bytes()).hexdigest()[:16]


def _ensure_model():
    global _model
    if _model is not None:
        return
    from sentence_transformers import SentenceTransformer
    _model = SentenceTransformer("all-MiniLM-L6-v2")
    log.info("Loaded embedding model: all-MiniLM-L6-v2 (384d)")


def _ensure_collection():
    """Load or (re)build the ChromaDB collection."""
    global _collection, _db_hash
    import chromadb

    current_hash = _file_hash()
    if not current_hash:
        log.warning("film_school.md not found at %s — RAG disabled", _MD_PATH)
        return

    # Already loaded and up-to-date?
    if _collection is not None and _db_hash == current_hash:
        return

    _ensure_model()

    client = chromadb.PersistentClient(path=str(_DB_DIR))

    # Check if collection exists and is current
    try:
        coll = client.get_collection(_COLLECTION_NAME)
        stored_hash = (coll.metadata or {}).get("source_hash", "")
        if stored_hash == current_hash:
            _collection = coll
            _db_hash = current_hash
            log.info("ChromaDB collection '%s' loaded (%d chunks, hash=%s)",
                     _COLLECTION_NAME, coll.count(), current_hash)
            return
        # Hash mismatch — rebuild
        log.info("film_school.md changed (stored=%s, current=%s) — rebuilding",
                 stored_hash, current_hash)
        client.delete_collection(_COLLECTION_NAME)
    except Exception:
        pass  # Collection doesn't exist yet

    # Build from scratch
    log.info("Building ChromaDB collection from %s", _MD_PATH)
    text = _MD_PATH.read_text(encoding="utf-8")
    chunks = _chunk_markdown(text)

    if not chunks:
        log.warning("No chunks extracted from film_school.md")
        return

    # Embed all chunks
    texts = [f"{c['section']} — {c['header']}\n{c['body']}" for c in chunks]
    embeddings = _model.encode(texts, show_progress_bar=False).tolist()

    coll = client.create_collection(
        name=_COLLECTION_NAME,
        metadata={"source_hash": current_hash},
    )
    coll.add(
        ids=[f"chunk_{i:03d}" for i in range(len(chunks))],
        documents=texts,
        embeddings=embeddings,
        metadatas=[{"section": c["section"], "header": c["header"]}
                   for c in chunks],
    )

    _collection = coll
    _db_hash = current_hash
    log.info("ChromaDB collection built: %d chunks embedded", len(chunks))


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def retrieve_film_context(
    query: str,
    top_k: int = 5,
) -> str:
    """
    Retrieve the top-K most relevant film school chunks for the given
    scene-context query string.

    Returns a formatted string block ready to inject into a system prompt
    as ``CINEMATOGRAPHY REFERENCE:``. If the RAG system isn't available
    (missing dependencies, missing film_school.md), returns an empty
    string so callers can degrade gracefully.

    Parameters
    ----------
    query : str
        Natural-language description of what the scene needs — assembled
        by the caller from section, energy, purpose, lyric anchor, etc.
    top_k : int
        Number of chunks to retrieve (default 5). Each chunk is ~200-400
        tokens. 5 chunks = ~1000-2000 tokens of targeted context.
    """
    try:
        _ensure_collection()
    except Exception as exc:
        log.warning("Film RAG init failed: %s — proceeding without "
                    "cinematography context", exc)
        return ""

    if _collection is None or _collection.count() == 0:
        return ""

    try:
        _ensure_model()
        query_embedding = _model.encode([query], show_progress_bar=False).tolist()
        results = _collection.query(
            query_embeddings=query_embedding,
            n_results=min(top_k, _collection.count()),
        )
    except Exception as exc:
        log.warning("Film RAG query failed: %s", exc)
        return ""

    docs = results.get("documents", [[]])[0]
    if not docs:
        return ""

    # Format as a clean reference block
    lines = ["CINEMATOGRAPHY REFERENCE (retrieved from film school knowledge base):"]
    for i, doc in enumerate(docs, 1):
        # Trim to just the body — the "Section — Header" prefix is for
        # embedding quality, not for the LLM to read
        lines.append(f"\n--- Reference {i} ---")
        lines.append(doc.strip())

    lines.append("\n--- End of references ---")
    lines.append("Use these techniques where appropriate for the current "
                 "scene. Do not force-fit techniques that don't match the "
                 "scene's energy and purpose.")

    block = "\n".join(lines)
    log.debug("Film RAG: retrieved %d chunks (%d tokens approx) for query: %s",
              len(docs), len(block.split()), query[:80])
    return block


def build_scene_query(scene: dict) -> str:
    """
    Build a RAG query string from a scene's metadata. Call this from
    scene_prompt_gen / timeline_planner / creative_director to get a
    query tailored to the scene's context.
    """
    parts = []
    if scene.get("section"):
        parts.append(f"song section: {scene['section']}")
    if scene.get("energy"):
        parts.append(f"energy level: {scene['energy']}")
    if scene.get("purpose"):
        parts.append(f"scene purpose: {scene['purpose']}")
    if scene.get("recommended_motion_intensity"):
        parts.append(f"motion: {scene['recommended_motion_intensity']}")
    if scene.get("cut_rate"):
        parts.append(f"cut rate: {scene['cut_rate']}")
    if scene.get("lyric_anchor"):
        parts.append(f"lyric: {scene['lyric_anchor']}")
    if scene.get("key_moment"):
        parts.append(f"key visual moment: {scene['key_moment']}")
    return ", ".join(parts) if parts else "music video scene"


def build_treatment_query(treatment: dict) -> str:
    """
    Build a RAG query string from the creative treatment for
    creative_director-level context.
    """
    parts = []
    if treatment.get("visual_style"):
        parts.append(f"visual style: {treatment['visual_style']}")
    if treatment.get("treatment_type"):
        parts.append(f"treatment: {treatment['treatment_type']}")
    if treatment.get("pacing_philosophy"):
        parts.append(f"pacing: {treatment['pacing_philosophy']}")
    if treatment.get("mood_arc"):
        parts.append(f"mood arc: {treatment['mood_arc']}")
    if treatment.get("shot_aggression"):
        parts.append(f"shot aggression: {treatment['shot_aggression']}")
    subjects = treatment.get("subject_suggestions", [])
    if subjects:
        parts.append(f"subjects: {', '.join(subjects[:3])}")
    return ", ".join(parts) if parts else "music video creative direction"
