"""
ComfyUI Client – handles communication with a local ComfyUI instance
for image generation (Z-Image Turbo) and video generation (LTX 2.3 ia2v).

Mirrors the KupkaProd ComfyUI client pattern: WebSocket for progress,
HTTP for prompt queueing, workflow template injection.
"""

from __future__ import annotations

import copy
import json
import logging
import os
import shutil
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import requests

from . import config

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Template paths
# ---------------------------------------------------------------------------
PACKAGE_DIR = Path(__file__).resolve().parent
KEYFRAME_TEMPLATE = PACKAGE_DIR / "keyframe_template.json"
IA2V_TEMPLATE = PACKAGE_DIR / "ia2v_template.json"

# ---------------------------------------------------------------------------
# Node IDs for keyframe template (Z-Image Turbo)
# ---------------------------------------------------------------------------
KF_PROMPT_NODE = "57:27"      # CLIPTextEncode – positive prompt
KF_SEED_NODE = "57:3"         # KSampler – seed
KF_LATENT_NODE = "57:13"      # EmptySD3LatentImage – width/height

# ---------------------------------------------------------------------------
# Node IDs for ia2v template (LTX 2.3 Image+Audio to Video)
# These are web-format node IDs that need conversion to API format.
# The workflow will be converted to API format at load time.
# ---------------------------------------------------------------------------
IA2V_PROMPT_NODE = "36"       # CLIPTextEncode – positive prompt
IA2V_NEG_PROMPT_NODE = "35"   # CLIPTextEncode – negative prompt
IA2V_SEED_NODE = "32"         # RandomNoise – seed
IA2V_IMAGE_NODE = "48"        # LoadImage – input image
IA2V_AUDIO_NODE = "60"        # VHS_LoadAudioUpload – audio
IA2V_LATENT_NODE = "22"       # EmptyLTXVLatentVideo – frame count
IA2V_SAVE_NODE = "47"         # SaveVideo – output
IA2V_RESIZE_NODE = "33"       # ResizeImageMaskNode – resolution


class ComfyUIClient:
    """Client for a local ComfyUI instance."""

    def __init__(self, host: str | None = None):
        self.host = host or config.get("comfyui_host", "127.0.0.1:8188")
        self.base_url = f"http://{self.host}"
        self.client_id = str(uuid.uuid4())
        self._ws = None
        # Local path (str) -> uploaded filename in ComfyUI's input/ folder.
        # Used by the Flux 2 keyframe path so each character reference image
        # is only uploaded once, even if it's shared across every scene in
        # a batch.
        self._upload_cache: Dict[str, str] = {}

    # ------------------------------------------------------------------
    # Health
    # ------------------------------------------------------------------

    def is_alive(self) -> bool:
        try:
            r = requests.get(f"{self.base_url}/system_stats", timeout=5)
            return r.status_code == 200
        except Exception:
            return False

    # ------------------------------------------------------------------
    # Prompt queueing
    # ------------------------------------------------------------------

    def queue_prompt(self, workflow: Dict[str, Any]) -> str:
        """Queue a workflow and return the prompt_id."""
        payload = {
            "prompt": workflow,
            "client_id": self.client_id,
        }
        r = requests.post(f"{self.base_url}/prompt", json=payload, timeout=30)
        r.raise_for_status()
        data = r.json()
        prompt_id = data.get("prompt_id", "")
        log.info("Queued prompt: %s", prompt_id)
        return prompt_id

    def wait_for_completion(
        self, prompt_id: str, timeout: int = 900, poll_interval: float = 2.0,
    ) -> Dict[str, Any]:
        """Poll /history until the prompt completes or timeout."""
        deadline = time.time() + timeout
        while time.time() < deadline:
            try:
                r = requests.get(f"{self.base_url}/history/{prompt_id}", timeout=10)
                if r.status_code == 200:
                    data = r.json()
                    if prompt_id in data:
                        entry = data[prompt_id]
                        status = entry.get("status", {})
                        if status.get("completed", False) or status.get("status_str") == "success":
                            log.info("Prompt %s completed", prompt_id)
                            return entry
                        if status.get("status_str") == "error":
                            log.error("Prompt %s failed: %s", prompt_id, status)
                            raise RuntimeError(f"ComfyUI execution error: {status}")
            except requests.RequestException as exc:
                log.debug("History poll error: %s", exc)
            time.sleep(poll_interval)
        raise TimeoutError(f"Prompt {prompt_id} did not complete within {timeout}s")

    # ------------------------------------------------------------------
    # Output extraction
    # ------------------------------------------------------------------

    def get_output_path(
        self, history: Dict[str, Any], output_type: str = "video",
    ) -> Optional[str]:
        """Extract the output file path from history."""
        outputs = history.get("outputs", {})
        for node_id, node_out in outputs.items():
            if output_type == "video":
                # ComfyUI SaveVideo puts videos under "images" with animated=true,
                # also check "videos" and "gifs" for other node types
                for item in (node_out.get("videos", [])
                             + node_out.get("gifs", [])
                             + node_out.get("images", [])):
                    filename = item.get("filename", "")
                    subfolder = item.get("subfolder", "")
                    # Accept if it's in "videos"/"gifs", or is an animated image (video file)
                    is_video = (filename.endswith((".mp4", ".webm", ".mov", ".avi", ".mkv"))
                                or node_out.get("animated", [False])[0] if node_out.get("animated") else False)
                    if filename and is_video:
                        return self._output_url(filename, subfolder, item.get("type", "output"))
            elif output_type == "image":
                for item in node_out.get("images", []):
                    filename = item.get("filename", "")
                    subfolder = item.get("subfolder", "")
                    if filename and not filename.endswith((".mp4", ".webm", ".mov")):
                        return self._output_url(filename, subfolder, item.get("type", "output"))
        return None

    def download_output(
        self, history: Dict[str, Any], dest: Path, output_type: str = "video",
    ) -> Optional[Path]:
        """Download the output file to dest."""
        url = self.get_output_path(history, output_type)
        if not url:
            log.warning("No %s output found in history", output_type)
            return None
        try:
            r = requests.get(url, timeout=60, stream=True)
            r.raise_for_status()
            dest.parent.mkdir(parents=True, exist_ok=True)
            with open(dest, "wb") as f:
                for chunk in r.iter_content(8192):
                    f.write(chunk)
            log.info("Downloaded %s → %s", output_type, dest)
            return dest
        except Exception as exc:
            log.error("Failed to download output: %s", exc)
            return None

    def _output_url(self, filename: str, subfolder: str, output_type: str) -> str:
        params = f"filename={filename}&subfolder={subfolder}&type={output_type}"
        return f"{self.base_url}/view?{params}"

    # ------------------------------------------------------------------
    # Image upload (for ia2v)
    # ------------------------------------------------------------------

    def upload_image(self, image_path: Path, name: str | None = None) -> str:
        """Upload an image to ComfyUI's input folder. Returns filename."""
        fname = name or image_path.name
        with open(image_path, "rb") as f:
            files = {"image": (fname, f, "image/png")}
            r = requests.post(f"{self.base_url}/upload/image", files=files, timeout=30)
            r.raise_for_status()
        data = r.json()
        uploaded_name = data.get("name", fname)
        log.info("Uploaded image: %s → %s", image_path.name, uploaded_name)
        return uploaded_name

    def upload_image_cached(self, image_path: Path) -> str:
        """
        Like :meth:`upload_image` but memoized on the absolute local path.
        Character reference images are reused across every scene in a
        project, so the Flux 2 keyframe path uses this to avoid re-uploading
        the same file dozens of times per run.
        """
        key = str(Path(image_path).resolve())
        cached = self._upload_cache.get(key)
        if cached:
            return cached
        # Make the uploaded filename unique enough that different projects
        # don't step on each other (ComfyUI's input/ is a flat namespace).
        unique = f"kpmv_{abs(hash(key)) % (10 ** 12):012d}_{Path(image_path).name}"
        uploaded = self.upload_image(Path(image_path), name=unique)
        self._upload_cache[key] = uploaded
        return uploaded

    def upload_audio(self, audio_path: Path, name: str | None = None) -> str:
        """Upload an audio file to ComfyUI's input folder. Returns filename."""
        fname = name or audio_path.name
        # ComfyUI uses the /upload/image endpoint for all file types,
        # with subfolder and type params to route to the right place
        with open(audio_path, "rb") as f:
            files = {"image": (fname, f, "application/octet-stream")}
            data = {"subfolder": "", "type": "input"}
            r = requests.post(f"{self.base_url}/upload/image", files=files,
                              data=data, timeout=60)
            r.raise_for_status()
        resp = r.json()
        uploaded_name = resp.get("name", fname)
        log.info("Uploaded audio: %s → %s", audio_path.name, uploaded_name)
        return uploaded_name

    # ------------------------------------------------------------------
    # Workflow building – Keyframe (Z-Image Turbo)
    # ------------------------------------------------------------------

    def build_keyframe_workflow(
        self,
        prompt_text: str,
        seed: int,
        width: int | None = None,
        height: int | None = None,
    ) -> Dict[str, Any]:
        """Build a keyframe generation workflow from the Z-Image Turbo template."""
        if not KEYFRAME_TEMPLATE.exists():
            raise FileNotFoundError(f"Keyframe template not found: {KEYFRAME_TEMPLATE}")
        with open(KEYFRAME_TEMPLATE) as f:
            wf = json.load(f)
        wf = copy.deepcopy(wf)

        w = width or config.get("image_width", 1024)
        h = height or config.get("image_height", 576)

        # Inject prompt
        _set_node_input(wf, KF_PROMPT_NODE, "text", prompt_text)
        # Inject seed
        _set_node_input(wf, KF_SEED_NODE, "seed", seed)
        # Inject resolution
        _set_node_input(wf, KF_LATENT_NODE, "width", w)
        _set_node_input(wf, KF_LATENT_NODE, "height", h)

        return wf

    # ------------------------------------------------------------------
    # Workflow building – Flux 2 keyframe with character references
    # ------------------------------------------------------------------

    def build_flux2_keyframe_workflow(
        self,
        prompt_text: str,
        seed: int,
        ref_image_filenames: List[str] | None = None,
        width: int | None = None,
        height: int | None = None,
        filename_prefix: str = "flux2_kf",
    ) -> Dict[str, Any]:
        """
        Build an API-format Flux 2 keyframe workflow with N chained
        ``ReferenceLatent`` nodes — one per supplied reference image.

        ``ref_image_filenames`` should be filenames already uploaded to
        ComfyUI's ``input/`` folder (use :meth:`upload_image_cached`).
        Pass ``None`` or an empty list for a pure text-to-image Flux 2
        generation. Flux 2's official max is 10 references — this
        function hard-caps at 10.

        All node IDs are short opaque strings — we don't go through
        ``web_to_api`` because the Flux 2 node pack uses the newer
        ``COMFY_DYNAMICCOMBO_V3`` input format and widget-only nodes
        that ``web_to_api`` misparses (same issue encountered in the
        rtx_video_upscaler app).
        """
        w = int(width or config.get("image_width", 1024))
        h = int(height or config.get("image_height", 1024))
        # Flux 2's VAE downsamples by 8 and patch_size is 2 → minimum
        # dimension alignment is 16. 32 was over-cautious and would snap
        # 432 down to 416 etc.
        w -= w % 16
        h -= h % 16

        unet_name = config.get("flux2_unet_name", "flux2-dev-Q6_K.gguf")
        clip_name = config.get("flux2_clip_name",
                               "mistral_3_small_flux2_bf16.safetensors")
        vae_name = config.get("flux2_vae_name", "flux2-vae.safetensors")
        guidance = float(config.get("flux2_guidance", 4.0))
        steps = int(config.get("flux2_steps", 20))
        sampler = config.get("flux2_sampler", "euler")

        refs = list(ref_image_filenames or [])[:10]  # BFL spec: max 10

        wf: Dict[str, Any] = {
            # ----- model / text encoder / vae loaders -----
            "unet": {
                "class_type": "UnetLoaderGGUF",
                "inputs": {"unet_name": unet_name},
            },
            "clip": {
                "class_type": "CLIPLoader",
                "inputs": {
                    "clip_name": clip_name,
                    "type": "flux2",
                    "device": "default",
                },
            },
            "vae": {
                "class_type": "VAELoader",
                "inputs": {"vae_name": vae_name},
            },

            # ----- prompt -----
            "prompt": {
                "class_type": "CLIPTextEncode",
                "inputs": {"text": prompt_text, "clip": ["clip", 0]},
            },

            # ----- sampler plumbing -----
            "empty_latent": {
                "class_type": "EmptyFlux2LatentImage",
                "inputs": {"width": w, "height": h, "batch_size": 1},
            },
            "sigmas": {
                "class_type": "Flux2Scheduler",
                "inputs": {"steps": steps, "width": w, "height": h},
            },
            "sampler_select": {
                "class_type": "KSamplerSelect",
                "inputs": {"sampler_name": sampler},
            },
            "noise": {
                "class_type": "RandomNoise",
                "inputs": {"noise_seed": int(seed)},
            },
        }

        # ----- chained ReferenceLatent nodes, one per reference image -----
        #
        # Each reference is encoded independently (load -> scale -> encode)
        # and then folded into the conditioning stream. Conditioning flows:
        #
        #   prompt -> ref_latent_1 -> ref_latent_2 -> ... -> ref_latent_N
        #          -> flux_guidance -> basic_guider -> sampler
        #
        # If there are zero references, the chain is just prompt->guidance.

        prev_cond: List[Any] = ["prompt", 0]
        for i, fname in enumerate(refs, start=1):
            load_id = f"ref_load_{i}"
            scale_id = f"ref_scale_{i}"
            encode_id = f"ref_encode_{i}"
            latent_id = f"ref_latent_{i}"

            wf[load_id] = {
                "class_type": "LoadImage",
                "inputs": {"image": fname},
            }
            wf[scale_id] = {
                "class_type": "ImageScaleToTotalPixels",
                "inputs": {
                    "image": [load_id, 0],
                    "upscale_method": "area",
                    "megapixels": 1.0,
                    "resolution_steps": 64,
                },
            }
            wf[encode_id] = {
                "class_type": "VAEEncode",
                "inputs": {
                    "pixels": [scale_id, 0],
                    "vae": ["vae", 0],
                },
            }
            wf[latent_id] = {
                "class_type": "ReferenceLatent",
                "inputs": {
                    "conditioning": prev_cond,
                    "latent": [encode_id, 0],
                },
            }
            prev_cond = [latent_id, 0]

        # ----- final guidance -> guider -> sampler -> decode -> save -----
        wf["flux_guidance"] = {
            "class_type": "FluxGuidance",
            "inputs": {
                "conditioning": prev_cond,
                "guidance": guidance,
            },
        }
        wf["guider"] = {
            "class_type": "BasicGuider",
            "inputs": {
                "model": ["unet", 0],
                "conditioning": ["flux_guidance", 0],
            },
        }
        wf["sampler"] = {
            "class_type": "SamplerCustomAdvanced",
            "inputs": {
                "noise": ["noise", 0],
                "guider": ["guider", 0],
                "sampler": ["sampler_select", 0],
                "sigmas": ["sigmas", 0],
                "latent_image": ["empty_latent", 0],
            },
        }
        wf["decode"] = {
            "class_type": "VAEDecode",
            "inputs": {
                "samples": ["sampler", 0],
                "vae": ["vae", 0],
            },
        }
        wf["save"] = {
            "class_type": "SaveImage",
            "inputs": {
                "images": ["decode", 0],
                "filename_prefix": filename_prefix,
            },
        }

        return wf

    # ------------------------------------------------------------------
    # Workflow building – Flux.1 Kontext keyframe with character references
    # ------------------------------------------------------------------

    def build_flux_kontext_keyframe_workflow(
        self,
        prompt_text: str,
        seed: int,
        ref_image_filenames: List[str] | None = None,
        width: int | None = None,
        height: int | None = None,
        filename_prefix: str = "kontext_kf",
    ) -> Dict[str, Any]:
        """
        Build an API-format Flux.1 Kontext [dev] keyframe workflow with N
        chained ``ReferenceLatent`` nodes — one per supplied reference image.

        Same reference mechanism as :meth:`build_flux2_keyframe_workflow`
        (each ref is VAE-encoded and folded into the conditioning stream),
        but on the 12B Kontext model instead of the 32B Flux 2 — ~2-3x
        faster keyframes. The generation latent is an empty SD3 latent at
        the target size with ``denoise=1.0``; identity comes purely from the
        reference conditioning (Redux/Kontext-style), so we generate a fresh
        scene that keeps the cast consistent rather than editing a ref.

        ``ref_image_filenames`` must already be uploaded to ComfyUI's
        ``input/`` folder (use :meth:`upload_image_cached`). Pass ``None`` or
        an empty list for pure text-to-image. Kontext caps usefully around 4
        references — this function hard-caps at 4.
        """
        w = int(width or config.get("image_width", 1024))
        h = int(height or config.get("image_height", 1024))
        # Flux VAE downsamples by 8, patch_size 2 → align to 16.
        w -= w % 16
        h -= h % 16

        unet_name = config.get("flux_kontext_unet_name",
                               "flux1-kontext-dev-Q4_K_M.gguf")
        clip_l = config.get("flux_kontext_clip_l_name", "clip_l.safetensors")
        t5 = config.get("flux_kontext_t5_name", "t5xxl_fp8_e4m3fn.safetensors")
        vae_name = config.get("flux_kontext_vae_name", "ae.safetensors")
        guidance = float(config.get("flux_kontext_guidance", 2.5))
        steps = int(config.get("flux_kontext_steps", 20))
        sampler = config.get("flux_kontext_sampler", "euler")
        scheduler = config.get("flux_kontext_scheduler", "simple")

        refs = list(ref_image_filenames or [])[:4]  # Kontext sweet spot

        # Support both GGUF and native safetensors UNet weights.
        if unet_name.lower().endswith(".gguf"):
            unet_node = {"class_type": "UnetLoaderGGUF",
                         "inputs": {"unet_name": unet_name}}
        else:
            unet_node = {"class_type": "UNETLoader",
                         "inputs": {"unet_name": unet_name,
                                    "weight_dtype": "default"}}

        wf: Dict[str, Any] = {
            # ----- model / dual text encoder / vae loaders -----
            "unet": unet_node,
            "clip": {
                "class_type": "DualCLIPLoader",
                "inputs": {
                    "clip_name1": t5,
                    "clip_name2": clip_l,
                    "type": "flux",
                },
            },
            "vae": {
                "class_type": "VAELoader",
                "inputs": {"vae_name": vae_name},
            },

            # ----- prompt -----
            "prompt": {
                "class_type": "CLIPTextEncode",
                "inputs": {"text": prompt_text, "clip": ["clip", 0]},
            },

            # ----- generation latent (fresh image at target size) -----
            "empty_latent": {
                "class_type": "EmptySD3LatentImage",
                "inputs": {"width": w, "height": h, "batch_size": 1},
            },
        }

        # ----- chained ReferenceLatent nodes, one per reference image -----
        #   prompt -> ref_latent_1 -> ... -> ref_latent_N -> flux_guidance
        # FluxKontextImageScale snaps each ref to a Kontext-supported size.
        prev_cond: List[Any] = ["prompt", 0]
        for i, fname in enumerate(refs, start=1):
            load_id = f"ref_load_{i}"
            scale_id = f"ref_scale_{i}"
            encode_id = f"ref_encode_{i}"
            latent_id = f"ref_latent_{i}"

            wf[load_id] = {
                "class_type": "LoadImage",
                "inputs": {"image": fname},
            }
            wf[scale_id] = {
                "class_type": "FluxKontextImageScale",
                "inputs": {"image": [load_id, 0]},
            }
            wf[encode_id] = {
                "class_type": "VAEEncode",
                "inputs": {"pixels": [scale_id, 0], "vae": ["vae", 0]},
            }
            wf[latent_id] = {
                "class_type": "ReferenceLatent",
                "inputs": {"conditioning": prev_cond, "latent": [encode_id, 0]},
            }
            prev_cond = [latent_id, 0]

        # ----- guidance + zeroed negative + KSampler -> decode -> save -----
        wf["flux_guidance"] = {
            "class_type": "FluxGuidance",
            "inputs": {"conditioning": prev_cond, "guidance": guidance},
        }
        wf["neg"] = {
            "class_type": "ConditioningZeroOut",
            "inputs": {"conditioning": ["prompt", 0]},
        }
        wf["sampler"] = {
            "class_type": "KSampler",
            "inputs": {
                "model": ["unet", 0],
                "positive": ["flux_guidance", 0],
                "negative": ["neg", 0],
                "latent_image": ["empty_latent", 0],
                "seed": int(seed),
                "steps": steps,
                "cfg": 1.0,
                "sampler_name": sampler,
                "scheduler": scheduler,
                "denoise": 1.0,
            },
        }
        wf["decode"] = {
            "class_type": "VAEDecode",
            "inputs": {"samples": ["sampler", 0], "vae": ["vae", 0]},
        }
        wf["save"] = {
            "class_type": "SaveImage",
            "inputs": {"images": ["decode", 0], "filename_prefix": filename_prefix},
        }

        return wf

    # ------------------------------------------------------------------
    # Workflow building – ia2v (LTX 2.3 Image+Audio to Video)
    # ------------------------------------------------------------------

    def build_ia2v_workflow(
        self,
        prompt_text: str,
        neg_prompt: str | None = None,
        seed: int = 0,
        image_filename: str = "",
        audio_filename: str = "",
        audio_start_time: float = 0.0,
        audio_duration: float = 10.0,
        frame_count: int = 97,
        width: int | None = None,
        height: int | None = None,
    ) -> Dict[str, Any]:
        """
        Build an ia2v workflow from the LTX 2.3 template.

        The template is in ComfyUI web format – we operate on the nodes list
        and convert/inject values by node ID.
        """
        if not IA2V_TEMPLATE.exists():
            raise FileNotFoundError(f"ia2v template not found: {IA2V_TEMPLATE}")
        with open(IA2V_TEMPLATE) as f:
            wf = json.load(f)
        wf = copy.deepcopy(wf)

        if neg_prompt is None:
            neg_prompt = config.NEGATIVE_PROMPT

        w = width or config.get("image_width", 1024)
        h = height or config.get("image_height", 576)

        # The web-format has a "nodes" list; find by id and set widgets_values
        nodes_by_id = {n["id"]: n for n in wf.get("nodes", [])}

        # Positive prompt [36]
        _set_web_widget(nodes_by_id, int(IA2V_PROMPT_NODE), 0, prompt_text)
        # Negative prompt [35]
        _set_web_widget(nodes_by_id, int(IA2V_NEG_PROMPT_NODE), 0, neg_prompt)
        # Seed [32]
        _set_web_widget(nodes_by_id, int(IA2V_SEED_NODE), 0, seed)
        # Input image [48]
        _set_web_widget(nodes_by_id, int(IA2V_IMAGE_NODE), 0, image_filename)
        # Audio [60] – dict-style widget
        audio_node = nodes_by_id.get(int(IA2V_AUDIO_NODE))
        if audio_node and isinstance(audio_node.get("widgets_values"), dict):
            audio_node["widgets_values"]["audio"] = audio_filename
            audio_node["widgets_values"]["start_time"] = audio_start_time
            audio_node["widgets_values"]["duration"] = audio_duration
            if "audiopreview" in audio_node["widgets_values"]:
                audio_node["widgets_values"]["audiopreview"]["params"]["filename"] = audio_filename
                audio_node["widgets_values"]["audiopreview"]["params"]["start_time"] = audio_start_time
                audio_node["widgets_values"]["audiopreview"]["params"]["duration"] = audio_duration
        # Frame count [22] – EmptyLTXVLatentVideo: [width, height, frames, batch]
        latent_node = nodes_by_id.get(int(IA2V_LATENT_NODE))
        if latent_node and isinstance(latent_node.get("widgets_values"), list):
            latent_node["widgets_values"][2] = frame_count
        # Resolution [33] – ResizeImageMaskNode: [mode, width, height, align, method]
        resize_node = nodes_by_id.get(int(IA2V_RESIZE_NODE))
        if resize_node and isinstance(resize_node.get("widgets_values"), list):
            resize_node["widgets_values"][1] = w
            resize_node["widgets_values"][2] = h

        # Convert web format → API format for ComfyUI /prompt endpoint
        api_wf = web_to_api(wf, self.base_url)
        return api_wf

    @staticmethod
    def calc_ltx_frames(duration_sec: float, fps: int = 24) -> int:
        """Calculate LTX-compatible frame count: must be 8n + 1."""
        raw = int(duration_sec * fps)
        # Round to nearest 8n+1
        n = max(1, round((raw - 1) / 8))
        return 8 * n + 1


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _set_node_input(
    wf: Dict[str, Any], node_id: str, key: str, value: Any,
) -> None:
    """Set an input value on an API-format workflow node."""
    if node_id in wf:
        wf[node_id]["inputs"][key] = value
    else:
        # Try auto-detect
        for nid, node in wf.items():
            if node.get("_meta", {}).get("title", "").lower() == key.lower():
                node["inputs"][key] = value
                return
        log.warning("Node %s not found in workflow", node_id)


def _set_web_widget(
    nodes_by_id: Dict[int, Dict], node_id: int, widget_idx: int, value: Any,
) -> None:
    """Set a widgets_values entry on a web-format node."""
    node = nodes_by_id.get(node_id)
    if not node:
        log.warning("Web node %d not found", node_id)
        return
    wv = node.get("widgets_values")
    if isinstance(wv, list) and widget_idx < len(wv):
        wv[widget_idx] = value
    elif isinstance(wv, list):
        log.warning("Widget index %d out of range for node %d (len=%d)", widget_idx, node_id, len(wv))


def web_to_api(web_wf: Dict[str, Any], base_url: str) -> Dict[str, Any]:
    """
    Convert a ComfyUI web-format workflow to API format.

    Queries /object_info to discover input names and map widgets_values
    positionally to the correct named inputs.

    Resolves GetNode/SetNode variable references into direct connections.
    """
    nodes = web_wf.get("nodes", [])
    links_list = web_wf.get("links", [])

    # Index nodes by id
    nodes_by_id: Dict[int, Dict] = {n["id"]: n for n in nodes}

    # Build link lookup: link_id → (source_node_id, source_output_slot)
    link_map: Dict[int, Tuple[int, int]] = {}
    for link in links_list:
        link_id, src_node, src_slot = link[0], link[1], link[2]
        link_map[link_id] = (src_node, src_slot)

    # ---- Resolve GetNode/SetNode references ----
    # SetNode receives a value on its input and "stores" it under a name.
    # GetNode retrieves that value by name and outputs it.
    # In API format, we need to bypass these and connect source → destination directly.

    # Step 1: Build SetNode lookup: name → (actual_source_node, actual_source_slot)
    set_node_sources: Dict[str, Tuple[int, int]] = {}
    set_node_ids = set()
    get_node_ids = set()

    for node in nodes:
        class_type = node.get("type", "")
        nid = node["id"]
        if class_type in ("SetNode", "SetNode_"):
            set_node_ids.add(nid)
            # The SetNode's widgets_values[0] is the variable name
            wv = node.get("widgets_values", [])
            var_name = wv[0] if isinstance(wv, list) and wv else str(nid)
            # The SetNode receives its value from its first input link
            for inp in node.get("inputs", []):
                link_id = inp.get("link")
                if link_id is not None and link_id in link_map:
                    set_node_sources[var_name] = link_map[link_id]
                    break
        elif class_type in ("GetNode", "GetNode_"):
            get_node_ids.add(nid)

    # Step 2: Build GetNode output remapping:
    # When any node connects FROM a GetNode, resolve to the SetNode's source
    get_node_remap: Dict[int, Tuple[int, int]] = {}  # get_node_id → (real_source_node, real_source_slot)
    for node in nodes:
        if node["id"] not in get_node_ids:
            continue
        wv = node.get("widgets_values", [])
        var_name = wv[0] if isinstance(wv, list) and wv else ""
        if var_name in set_node_sources:
            get_node_remap[node["id"]] = set_node_sources[var_name]

    # Patch link_map: any link coming FROM a GetNode → remap to the real source
    for link in links_list:
        link_id, src_node, src_slot = link[0], link[1], link[2]
        if src_node in get_node_remap:
            real_src, real_slot = get_node_remap[src_node]
            link_map[link_id] = (real_src, real_slot)

    # Also handle links coming FROM a SetNode's output (SetNode passes through)
    for link in links_list:
        link_id, src_node, src_slot = link[0], link[1], link[2]
        if src_node in set_node_ids:
            src_n = nodes_by_id.get(src_node, {})
            wv = src_n.get("widgets_values", [])
            var_name = wv[0] if isinstance(wv, list) and wv else ""
            if var_name in set_node_sources:
                link_map[link_id] = set_node_sources[var_name]

    # ---- Nodes to skip (web-UI-only) ----
    skip_types = {"Reroute", "Note", "PrimitiveNode",
                  "GetNode", "SetNode", "GetNode_", "SetNode_"}

    # Fetch object_info from ComfyUI for input definitions
    try:
        r = requests.get(f"{base_url}/object_info", timeout=30)
        r.raise_for_status()
        object_info = r.json()
    except Exception as exc:
        raise RuntimeError(f"Cannot fetch /object_info for workflow conversion: {exc}")

    api_wf: Dict[str, Any] = {}

    for node in nodes:
        node_id = str(node["id"])
        class_type = node.get("type", "")

        # Skip muted / bypassed nodes (mode 2 or 4)
        if node.get("mode", 0) in (2, 4):
            continue

        if class_type in skip_types:
            continue

        node_def = object_info.get(class_type, {})
        if not node_def:
            log.warning("Node type '%s' (id=%s) not in object_info – skipping", class_type, node_id)
            continue

        required = node_def.get("input", {}).get("required", {})
        optional = node_def.get("input", {}).get("optional", {})

        # All defined inputs in definition order
        all_inputs = list(required.items()) + list(optional.items())

        # Connected inputs (socket/link inputs) in the web format
        web_inputs = node.get("inputs", [])
        connected_names = set()
        api_inputs: Dict[str, Any] = {}

        # 1) Map connected (linked) inputs — uses patched link_map with Get/Set resolved
        for inp in web_inputs:
            name = inp["name"]
            link_id = inp.get("link")
            if link_id is not None and link_id in link_map:
                src_node, src_slot = link_map[link_id]
                api_inputs[name] = [str(src_node), src_slot]
                connected_names.add(name)

        # 2) Map widget values
        wv = node.get("widgets_values")
        if wv is not None and isinstance(wv, dict):
            # Dict-style widgets (e.g. VHS_LoadAudioUpload) – use directly
            for k, v in wv.items():
                if k not in connected_names and k != "audiopreview":
                    api_inputs[k] = v
        elif wv is not None and isinstance(wv, list):
            # widgets_values has positions for ALL widget-type inputs (from
            # object_info), even connected ones. We must consume positions for
            # connected inputs but only store values for non-connected ones.
            #
            # After processing object_info inputs, handle any dot-notation
            # dynamic inputs from the web node that aren't in object_info.

            # Use the web node's own input list as the canonical source for
            # widget value ordering. This handles dot-notation dynamic inputs
            # (resize_type.width etc.) that object_info doesn't list, and
            # correctly tracks positions for connected inputs.
            #
            # Walk through web_inputs in order. For each non-connected input,
            # consume a wv position and store the value. For connected inputs
            # that are widget-compatible types, consume the position but skip.
            # Pure socket types (MODEL, CLIP, etc.) don't have wv positions.

            # Determine which input types are widget-compatible via object_info
            obj_widget_types = {}
            for inp_name, inp_spec in all_inputs:
                inp_type = inp_spec[0] if isinstance(inp_spec, (list, tuple)) else inp_spec
                is_widget = (
                    isinstance(inp_type, list)
                    or (isinstance(inp_type, str) and inp_type in (
                        "INT", "FLOAT", "STRING", "BOOLEAN", "COMBO",
                    ))
                    or (isinstance(inp_type, str) and "COMBO" in inp_type)
                    or (isinstance(inp_type, str) and "DYNAMIC" in inp_type)
                )
                if is_widget:
                    obj_widget_types[inp_name] = inp_type

            wi = 0
            for inp in web_inputs:
                name = inp["name"]
                has_link = inp.get("link") is not None

                # Determine if this input consumes a wv position
                if name in obj_widget_types:
                    consumes_wv = True
                elif "." in name:
                    # Dot-notation dynamic sub-input (e.g. resize_type.width)
                    consumes_wv = not has_link
                else:
                    # Check web type hint — pure socket types don't consume
                    web_type = inp.get("type", "")
                    consumes_wv = web_type in ("INT", "FLOAT", "STRING", "BOOLEAN",
                                                "COMBO", "COMFY_DYNAMICCOMBO_V3",
                                                "") and not has_link

                if not consumes_wv and has_link and name in obj_widget_types:
                    # Connected widget-type input — still consumes a wv position
                    if wi < len(wv):
                        wi += 1
                        # Skip control_after_generate
                        ot = obj_widget_types.get(name, "")
                        if ot == "INT" and wi < len(wv) and isinstance(wv[wi], str) and wv[wi] in (
                            "fixed", "increment", "decrement", "randomize",
                        ):
                            wi += 1
                    continue

                if not consumes_wv:
                    continue

                if wi >= len(wv):
                    break

                if name not in connected_names:
                    api_inputs[name] = wv[wi]

                wi += 1

                # Skip control_after_generate
                ot = obj_widget_types.get(name, "")
                if ot == "INT" and wi < len(wv) and isinstance(wv[wi], str) and wv[wi] in (
                    "fixed", "increment", "decrement", "randomize",
                ):
                    wi += 1

        api_wf[node_id] = {
            "class_type": class_type,
            "inputs": api_inputs,
        }

    return api_wf
