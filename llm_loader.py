"""Lightweight loader for a local HuggingFace text-generation model.

Downloads on first run to ``hf_model_cache`` and loads from cache later.
"""

import os
try:
    import torch
except Exception:  # pragma: no cover - allow running without torch installed
    torch = None

try:
    from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
except Exception:  # pragma: no cover - fallback when transformers not available
    AutoTokenizer = None
    AutoModelForCausalLM = None
    pipeline = None

from typing import Any

# ── Configuration ────────────────────────────────────────────────────────────
MODEL_ID = os.getenv("HF_MODEL_ID", "Qwen/Qwen2.5-0.5B-Instruct")
MODEL_CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hf_model_cache")
MAX_NEW_TOKENS = 512
ALLOW_DUMMY_FALLBACK = os.getenv("ALLOW_DUMMY_LLM", "0") == "1"
# ─────────────────────────────────────────────────────────────────────────────

_llm_instance = None  # singleton
_tokenizer    = None
_raw_pipeline = None


def load_local_llm(model_id: str = MODEL_ID) -> Any:
    """Return a local HuggingFace text-generation pipeline.

    Downloads the model to ``MODEL_CACHE_DIR`` on first call.
    """
    global _llm_instance, _tokenizer, _raw_pipeline
    if _llm_instance is not None:
        return _llm_instance

    # If HF stack not installed, either raise or use a small dummy fallback when explicitly allowed.
    if torch is None or AutoTokenizer is None or AutoModelForCausalLM is None or pipeline is None:
        if not ALLOW_DUMMY_FALLBACK:
            raise RuntimeError("Missing torch/transformers. Install dependencies or set ALLOW_DUMMY_LLM=1.")
        print("[Warning] HF stack unavailable; using dummy fallback.")

        class DummyTokenizer:
            def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
                parts = []
                for m in messages:
                    role = m.get("role", "user")
                    parts.append(f"[{role}] {m.get('content', '')}")
                return "\n".join(parts)

        class DummyPipeline:
            def __call__(self, prompt, max_new_tokens=128, **kwargs):
                reply = "[DUMMY MODEL] " + (prompt.splitlines()[-1][:200])
                return [{"generated_text": reply}]

        _tokenizer = DummyTokenizer()
        _raw_pipeline = DummyPipeline()
        _llm_instance = _raw_pipeline
        return _llm_instance

    # Choose device/dtype.
    if torch is None:
        device = "cpu"
        dtype = None
    else:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype  = torch.float16 if torch.cuda.is_available() else torch.float32

    os.makedirs(MODEL_CACHE_DIR, exist_ok=True)

    print(f"[Loading] model '{model_id}' ...")
    if os.path.exists(os.path.join(MODEL_CACHE_DIR, "models--" + model_id.replace("/", "--"))):
        print("   (found in local cache - no download needed)")
    else:
        print(f"   First run: downloading to '{MODEL_CACHE_DIR}' ...")

    _tokenizer = AutoTokenizer.from_pretrained(
        model_id,
        cache_dir=MODEL_CACHE_DIR,
    )

    model_kwargs = {"cache_dir": MODEL_CACHE_DIR}
    if dtype is not None:
        model_kwargs["torch_dtype"] = dtype
    if torch is not None and torch.cuda.is_available():
        model_kwargs["device_map"] = "auto"

    model = AutoModelForCausalLM.from_pretrained(model_id, **model_kwargs)

    _raw_pipeline = pipeline(
        "text-generation",
        model=model,
        tokenizer=_tokenizer,
        max_new_tokens=MAX_NEW_TOKENS,
        do_sample=False,          # deterministic (equivalent to temperature=0)
        repetition_penalty=1.1,
        return_full_text=False,   # only return the newly generated tokens
    )

    _llm_instance = _raw_pipeline

    print(f"[OK] Model loaded on {device.upper()}.\n")
    return _llm_instance


def get_tokenizer():
    """Return the loaded tokenizer (call load_local_llm first)."""
    return _tokenizer


def get_raw_pipeline():
    """Return the raw HuggingFace pipeline (call load_local_llm first)."""
    return _raw_pipeline
