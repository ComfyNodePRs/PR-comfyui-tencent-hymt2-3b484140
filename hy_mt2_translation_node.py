"""
ComfyUI Custom Node: Tencent Hy-MT2 Translation
Supports: tencent/Hy-MT2-1.8B, tencent/Hy-MT2-7B-FP8, tencent/Hy-MT2-7B

Models are downloaded to:
  <ComfyUI root>/models/hy-mt2/<model-name>/
and never written to the HuggingFace cache (~/.cache/huggingface).
"""

import os
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# ── Resolve ComfyUI root ──────────────────────────────────────────────────────
# folder_paths is always importable inside a ComfyUI process.
try:
    import folder_paths  # type: ignore

    _COMFYUI_ROOT = Path(folder_paths.base_path)
except Exception:
    # Fallback: walk up from this file until we find the models/ sibling.
    _here = Path(__file__).resolve()
    _COMFYUI_ROOT = _here
    for _ in range(6):
        _COMFYUI_ROOT = _COMFYUI_ROOT.parent
        if (_COMFYUI_ROOT / "models").is_dir():
            break

_MODELS_BASE = _COMFYUI_ROOT / "models" / "hy-mt2"

# ── In-process model cache ────────────────────────────────────────────────────
_model_cache: dict = {}


def _local_model_dir(model_id: str) -> Path:
    """
    Return the local directory for a given HF model id.

    'tencent/Hy-MT2-7B'  →  <ComfyUI>/models/hy-mt2/Hy-MT2-7B/
    """
    model_name = model_id.split("/")[-1]
    return _MODELS_BASE / model_name


def _load_model(model_id: str):
    """
    Load (and cache) the tokenizer + model for *model_id*.

    If the model has not been downloaded yet it is fetched from HuggingFace
    and saved directly into the ComfyUI models directory; the HF cache is
    intentionally bypassed (local_files_only=False the first time, then
    local_files_only=True from the saved snapshot).
    """
    if model_id in _model_cache:
        return _model_cache[model_id]

    local_dir = _local_model_dir(model_id)
    local_dir.mkdir(parents=True, exist_ok=True)

    # Detect whether the model files are already present.
    already_downloaded = any(
        f.suffix in {".safetensors", ".bin", ".pt", ".json"}
        for f in local_dir.iterdir()
    ) if local_dir.exists() and any(local_dir.iterdir()) else False

    if already_downloaded:
        print(f"[HyMT2] Loading from local dir: {local_dir}")
        load_source = str(local_dir)
        extra_kwargs = {"local_files_only": True}
    else:
        print(f"[HyMT2] Downloading '{model_id}' → {local_dir}")
        load_source = model_id
        extra_kwargs = {
            "cache_dir": str(local_dir),   # write files here …
            # HF still creates a small cache sub-structure; we disable the
            # global cache env var so nothing leaks to ~/.cache/huggingface.
        }
        # Override HF_HOME so the HuggingFace library never touches the
        # default cache directory during this download.
        os.environ.setdefault("HF_HOME", str(_MODELS_BASE / ".hf_home"))

    tokenizer = AutoTokenizer.from_pretrained(
        load_source,
        trust_remote_code=True,
        **extra_kwargs,
    )
    model = AutoModelForCausalLM.from_pretrained(
        load_source,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
        **extra_kwargs,
    )
    model.eval()

    # Persist tokenizer & model to the local dir so next load is offline.
    if not already_downloaded:
        print(f"[HyMT2] Saving model snapshot to {local_dir} …")
        tokenizer.save_pretrained(str(local_dir))
        model.save_pretrained(str(local_dir))
        print(f"[HyMT2] Saved.")

    _model_cache[model_id] = (model, tokenizer)
    print(f"[HyMT2] Ready: {model_id}")
    return _model_cache[model_id]


# ── Node definition ───────────────────────────────────────────────────────────

class HyMT2TranslationNode:
    """
    Tencent Hy-MT2 Translation Node for ComfyUI.

    Translates input text using one of the Hy-MT2 multilingual translation
    models.  Models are stored under <ComfyUI>/models/hy-mt2/.
    """

    SUPPORTED_MODELS = [
        "tencent/Hy-MT2-1.8B",
        "tencent/Hy-MT2-7B",
        "tencent/Hy-MT2-7B-FP8",
    ]

    CATEGORY = "text/translation"
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("translated_text",)
    FUNCTION = "translate"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "text": (
                    "STRING",
                    {
                        "multiline": True,
                        "default": "",
                        "tooltip": "The text to translate.",
                    },
                ),
                "model": (
                    cls.SUPPORTED_MODELS,
                    {
                        "default": "tencent/Hy-MT2-1.8B",
                        "tooltip": "Which Hy-MT2 model variant to use.",
                    },
                ),
            },
            "optional": {
                "instruction": (
                    "STRING",
                    {
                        "multiline": True,
                        "default": "Translate the following text into Chinese:",
                        "tooltip": (
                            "Task instruction prepended to the source text. "
                            "Change this to target a different language."
                        ),
                    },
                ),
                "max_tokens": (
                    "INT",
                    {
                        "default": 4096,
                        "min": 64,
                        "max": 8192,
                        "step": 64,
                        "tooltip": "Maximum number of new tokens to generate.",
                    },
                ),
                "temperature": (
                    "FLOAT",
                    {
                        "default": 0.7,
                        "min": 0.0,
                        "max": 2.0,
                        "step": 0.01,
                        "tooltip": "Sampling temperature. 0 = greedy/deterministic.",
                    },
                ),
                "top_p": (
                    "FLOAT",
                    {
                        "default": 0.6,
                        "min": 0.0,
                        "max": 1.0,
                        "step": 0.01,
                        "tooltip": "Nucleus sampling probability mass.",
                    },
                ),
                "top_k": (
                    "INT",
                    {
                        "default": 20,
                        "min": 0,
                        "max": 200,
                        "step": 1,
                        "tooltip": "Top-K sampling. 0 disables top-k filtering.",
                    },
                ),
                "repetition_penalty": (
                    "FLOAT",
                    {
                        "default": 1.05,
                        "min": 1.0,
                        "max": 2.0,
                        "step": 0.01,
                        "tooltip": "Penalty for repeating tokens. 1.0 = no penalty.",
                    },
                ),
            },
        }

    def translate(
        self,
        text: str,
        model: str,
        instruction: str = "Translate the following text into Chinese:",
        max_tokens: int = 4096,
        temperature: float = 0.7,
        top_p: float = 0.6,
        top_k: int = 20,
        repetition_penalty: float = 1.05,
    ):
        if not text.strip():
            return ("",)

        loaded_model, tokenizer = _load_model(model)

        # Build the prompt: instruction + blank line + source text
        prompt = f"{instruction.strip()}\n\n{text.strip()}"
        messages = [{"role": "user", "content": prompt}]

        inputs = tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            return_tensors="pt",
        ).to(loaded_model.device)

        # temperature=0 → greedy decode (do_sample must be False)
        gen_kwargs: dict = dict(
            input_ids=inputs,
            max_new_tokens=max_tokens,
            repetition_penalty=repetition_penalty,
        )
        if temperature > 0.0:
            gen_kwargs["do_sample"] = True
            gen_kwargs["temperature"] = temperature
            gen_kwargs["top_p"] = top_p
            if top_k > 0:
                gen_kwargs["top_k"] = top_k
        else:
            gen_kwargs["do_sample"] = False

        with torch.no_grad():
            outputs = loaded_model.generate(**gen_kwargs)

        # Strip the prompt tokens before decoding
        prompt_length = inputs.shape[-1]
        response = tokenizer.decode(
            outputs[0][prompt_length:],
            skip_special_tokens=True,
        )

        return (response.strip(),)


# ── ComfyUI registration ──────────────────────────────────────────────────────

NODE_CLASS_MAPPINGS = {
    "HyMT2TranslationNode": HyMT2TranslationNode,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "HyMT2TranslationNode": "Hy-MT2 Translation (Tencent)",
}
