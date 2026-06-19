"""
Unified LLM interface – routes text calls through Ollama or OpenRouter,
vision calls always through Ollama (local multimodal model).

Mirrors the KupkaProd dual-backend pattern with identical return format.
"""

from __future__ import annotations

import base64
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests

from . import config

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def chat(
    model: str | None = None,
    messages: List[Dict[str, Any]] | None = None,
    options: Dict[str, Any] | None = None,
    images: List[str] | None = None,
    system: str | None = None,
) -> Dict[str, Any]:
    """
    Send a chat completion request.

    Parameters
    ----------
    model : str, optional
        Model name (defaults to config creative model).
    messages : list[dict]
        Conversation messages ``[{role, content}]``.
    options : dict, optional
        Generation options (num_predict, temperature, …).
    images : list[str], optional
        Base64-encoded images to attach to the last user message.
    system : str, optional
        Convenience – prepended as ``{role: system, content: …}``.

    Returns
    -------
    dict  ``{message: {role: "assistant", content: str}}``
    """
    if messages is None:
        messages = []
    if model is None:
        model = config.get("ollama_model_creative")

    # Prepend system message if provided
    if system and (not messages or messages[0].get("role") != "system"):
        messages = [{"role": "system", "content": system}] + messages

    # Attach images to last user message if provided
    if images:
        for msg in reversed(messages):
            if msg.get("role") == "user":
                msg["images"] = images
                break

    has_images = images or any(m.get("images") for m in messages)

    # Route: OpenRouter for text calls when enabled, Ollama for vision or when OR is off
    if _is_openrouter_active() and not has_images:
        return _chat_openrouter(messages, options)
    return _chat_ollama(model, messages, options)


def chat_quick(
    prompt: str,
    system: str | None = None,
    model: str | None = None,
    temperature: float = 0.7,
    max_tokens: int | None = None,
    json_mode: bool = False,
) -> str:
    """Convenience: single-turn text call, returns content string."""
    if model is None:
        model = config.get("ollama_model_fast")
    if max_tokens is None:
        max_tokens = config.get("llm_token_limit", 8192)
    resp = chat(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        system=system,
        options={"num_predict": max_tokens, "temperature": temperature, "json_mode": json_mode},
    )
    return resp["message"]["content"]


def chat_vision(
    prompt: str,
    image_paths: List[str | Path],
    system: str | None = None,
    model: str | None = None,
    temperature: float = 0.4,
    max_tokens: int = 4096,
    json_mode: bool = False,
) -> str:
    """Vision call – always local Ollama. Returns content string."""
    if model is None:
        model = config.get("ollama_model_creative")
    imgs_b64: List[str] = []
    for p in image_paths:
        with open(p, "rb") as f:
            imgs_b64.append(base64.b64encode(f.read()).decode())
    resp = chat(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        system=system,
        images=imgs_b64,
        options={"num_predict": max_tokens, "temperature": temperature, "json_mode": json_mode},
    )
    return resp["message"]["content"]


# ---------------------------------------------------------------------------
# Ollama backend
# ---------------------------------------------------------------------------

def _chat_ollama(
    model: str,
    messages: List[Dict[str, Any]],
    options: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    host = config.get("ollama_host", "http://localhost:11434")
    url = f"{host}/api/chat"
    payload: Dict[str, Any] = {
        "model": model,
        "messages": messages,
        "stream": False,
    }
    # Enable Ollama's native JSON mode when the prompt asks for JSON output
    if options and options.pop("json_mode", False):
        payload["format"] = "json"
    if options:
        payload["options"] = options
    log.debug("Ollama request → %s  model=%s  msgs=%d", url, model, len(messages))
    try:
        r = requests.post(url, json=payload, timeout=600)
        r.raise_for_status()
        data = r.json()
        return {"message": data.get("message", {"role": "assistant", "content": ""})}
    except Exception as exc:
        log.error("Ollama call failed: %s", exc)
        raise


# ---------------------------------------------------------------------------
# OpenRouter backend
# ---------------------------------------------------------------------------

def _is_openrouter_active() -> bool:
    return bool(
        config.get("openrouter_enabled")
        and config.get("openrouter_api_key")
        and config.get("openrouter_model")
    )


def _chat_openrouter(
    messages: List[Dict[str, Any]],
    options: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    api_key = config.get("openrouter_api_key")
    model = config.get("openrouter_model")
    url = "https://openrouter.ai/api/v1/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    opts = dict(options or {})
    json_mode = opts.pop("json_mode", False)
    max_tokens = opts.get("num_predict", config.get("llm_token_limit", 8192))
    temperature = opts.get("temperature", 0.7)
    # Strip images and Ollama-specific keys from messages
    clean = []
    for m in messages:
        clean.append({k: v for k, v in m.items() if k != "images"})
    payload: Dict[str, Any] = {
        "model": model,
        "messages": clean,
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    if json_mode:
        payload["response_format"] = {"type": "json_object"}
    log.debug("OpenRouter request → %s  model=%s  json_mode=%s", url, model, json_mode)
    try:
        r = requests.post(url, json=payload, headers=headers, timeout=300)
        r.raise_for_status()
        data = r.json()
        choice = data["choices"][0]["message"]
        return {"message": {"role": choice["role"], "content": choice["content"]}}
    except Exception as exc:
        log.error("OpenRouter call failed: %s", exc)
        raise


# ---------------------------------------------------------------------------
# OpenRouter image generation
# ---------------------------------------------------------------------------

def is_openrouter_image_active() -> bool:
    """Check if OpenRouter image generation is configured and enabled."""
    return bool(
        config.get("openrouter_image_enabled")
        and config.get("openrouter_api_key")
        and config.get("openrouter_image_model")
    )


def generate_image_openrouter(
    prompt: str,
    dest_path: Path,
    width: int = 1024,
    height: int = 576,
) -> Optional[Path]:
    """
    Generate an image via OpenRouter's image generation endpoint.
    Returns the path to the saved image file, or None on failure.
    """
    api_key = config.get("openrouter_api_key")
    model = config.get("openrouter_image_model")
    if not api_key or not model:
        log.error("OpenRouter image: missing api key or model")
        return None

    url = "https://openrouter.ai/api/v1/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    # OpenRouter's image models use the chat completions endpoint with
    # modalities parameter to request image output
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "modalities": ["image", "text"],
    }
    log.info("OpenRouter image: generating via %s", model)
    try:
        r = requests.post(url, json=payload, headers=headers, timeout=300)
        r.raise_for_status()
        data = r.json()

        # Extract the image — it could be in several places depending on the model
        message = data.get("choices", [{}])[0].get("message", {})

        # Check for images array in message
        images = message.get("images", [])
        image_url = None
        image_b64 = None

        for img in images:
            if isinstance(img, dict):
                img_url = img.get("image_url", {})
                if isinstance(img_url, dict):
                    url_val = img_url.get("url", "")
                    if url_val.startswith("data:image"):
                        # base64 data URL
                        image_b64 = url_val.split(",", 1)[1]
                        break
                    elif url_val.startswith("http"):
                        image_url = url_val
                        break

        if not image_url and not image_b64:
            log.error("OpenRouter image: no image in response: %s", str(data)[:500])
            return None

        dest_path.parent.mkdir(parents=True, exist_ok=True)
        if image_b64:
            import base64 as _b64
            dest_path.write_bytes(_b64.b64decode(image_b64))
        else:
            img_r = requests.get(image_url, timeout=120)
            img_r.raise_for_status()
            dest_path.write_bytes(img_r.content)

        log.info("OpenRouter image saved → %s", dest_path)
        return dest_path
    except Exception as exc:
        log.error("OpenRouter image generation failed: %s", exc)
        return None


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

def is_ollama_reachable() -> bool:
    """Quick health check."""
    host = config.get("ollama_host", "http://localhost:11434")
    try:
        r = requests.get(f"{host}/api/tags", timeout=5)
        return r.status_code == 200
    except Exception:
        return False


def ensure_ollama_running() -> bool:
    """Start Ollama if it isn't running. Returns True if reachable afterwards."""
    import subprocess
    import time

    if is_ollama_reachable():
        return True

    log.info("Ollama not running – attempting to start it...")

    # Kill stale processes first
    try:
        subprocess.run(["taskkill", "/f", "/im", "ollama.exe"],
                       capture_output=True, timeout=10)
        subprocess.run(["taskkill", "/f", "/im", "ollama_llama_server.exe"],
                       capture_output=True, timeout=10)
        time.sleep(2)
    except Exception:
        pass

    # Start Ollama serve in background
    try:
        subprocess.Popen(
            ["ollama", "serve"],
            creationflags=subprocess.CREATE_NO_WINDOW,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except FileNotFoundError:
        log.error("ollama not found on PATH – install from https://ollama.com")
        return False

    # Wait up to 30s for it to come up
    deadline = time.time() + 30
    while time.time() < deadline:
        if is_ollama_reachable():
            log.info("Ollama started and ready.")
            return True
        time.sleep(1)

    log.warning("Ollama did not respond within 30s after starting")
    return False


def list_ollama_models() -> List[str]:
    """Return available model names from local Ollama."""
    host = config.get("ollama_host", "http://localhost:11434")
    try:
        r = requests.get(f"{host}/api/tags", timeout=5)
        r.raise_for_status()
        return [m["name"] for m in r.json().get("models", [])]
    except Exception:
        return []


def parse_json_from_llm(text: str) -> Any:
    """
    Extract JSON from LLM output.  Handles markdown fences and trailing text.
    Falls back to LLM self-repair on parse failure.
    """
    # Strip markdown fences
    cleaned = text.strip()
    if "```json" in cleaned:
        cleaned = cleaned.split("```json", 1)[1]
    if "```" in cleaned:
        cleaned = cleaned.split("```", 1)[0]
    cleaned = cleaned.strip()

    # Attempt direct parse
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    # Find first { or [ and last } or ]
    start = -1
    for i, c in enumerate(cleaned):
        if c in "{[":
            start = i
            break
    if start >= 0:
        end = max(cleaned.rfind("}"), cleaned.rfind("]"))
        if end > start:
            try:
                return json.loads(cleaned[start : end + 1])
            except json.JSONDecodeError:
                pass

    # LLM self-repair
    log.warning("JSON parse failed – attempting LLM repair")
    try:
        fixed = chat_quick(
            f"Fix this malformed JSON and return ONLY valid JSON:\n\n{text[:4000]}",
            temperature=0.1,
            max_tokens=4096,
            json_mode=True,
        )
        return parse_json_from_llm(fixed)  # one recursion level
    except Exception:
        log.error("JSON repair also failed")
        raise ValueError(f"Could not parse JSON from LLM output: {text[:500]}")
