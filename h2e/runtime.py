"""NavGPT model, processor, history and adapter helpers."""

from __future__ import annotations

import base64
import contextlib
import hashlib
import json
import random
from pathlib import Path

import navgpt.vla.agent as vla_agent
import numpy as np
import torch
from navgpt.vla.agent import (
    NavGPTVLA,
    recover_absolute_waypoints,
    sample_indices,
    sample_latest_indices,
)
from navgpt.vla.api import DEFAULTS as API_DEFAULTS
from navgpt.vla.images import decode_base64_to_image
from navgpt.vla.runtime.embodiments import ROBOT_SCALE_CONFIGS
from navgpt.vla.runtime.inference import MODEL_INPUTS

VIEWS = ("front", "right", "back", "left")  # wire order of /act, = camera index 0..3

# Agent options exactly as navgpt.vla.api.main builds NavGPTVLA (view_num=4, codec on,
# sample_mode random); values come from the official DEFAULTS so they cannot drift.
AGENT_OPTIONS = {
    "view_num": 4,
    "camera_weights": API_DEFAULTS["camera_weights"],
    "max_nav_vis_tokens": API_DEFAULTS["max_nav_vis_tokens"],
    "temporal_decay": API_DEFAULTS["temporal_decay"],
    "min_tokens_per_image": API_DEFAULTS["min_tokens_per_image"],
    "max_tokens_per_image": API_DEFAULTS["max_tokens_per_image"],
    "max_sample_size": API_DEFAULTS["max_sample_size"],
    "robot_type": API_DEFAULTS["robot_type"],
}

ADAPTER_WEIGHTS = "adapter_model.safetensors"
HEAD_FILE = "action_head.safetensors"  # bf16 (checkpoint dtype), used for serving
HEAD_FILE_FP32 = "action_head_fp32.safetensors"  # fp32 master copy, used to resume
META_FILE = "metadata.json"


# ---------------------------------------------------------------------------
# Small utilities
# ---------------------------------------------------------------------------


def sha256_file(path, chunk=1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def md5_file(path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        h.update(fh.read())
    return h.hexdigest()


def code_fingerprint() -> dict:
    """md5 of the release modules and of the official VLA files it relies on."""
    here = Path(__file__).resolve().parent
    vla_dir = Path(vla_agent.__file__).resolve().parent
    files = {f"h2e/{p.name}": p for p in sorted(here.glob("*.py"))}
    for rel in (
        "agent.py",
        "api.py",
        "images.py",
        "navigation.py",
        "runtime/inference.py",
        "runtime/embodiments.py",
        "runtime/models/modeling_navgpt3.py",
        "runtime/models/image_processing_navgpt3.py",
        "runtime/models/processing_navgpt3.py",
        "runtime/models/configuration_navgpt3.py",
    ):
        files[f"navgpt/vla/{rel}"] = vla_dir / rel
    return {k: md5_file(v) for k, v in files.items() if v.exists()}


def env_versions() -> dict:
    import transformers

    out = {"torch": torch.__version__, "transformers": transformers.__version__}
    try:
        import peft

        out["peft"] = peft.__version__
    except ImportError:
        out["peft"] = None
    return out


# ---------------------------------------------------------------------------
# Waypoint normalisation (embodiments.py) and frames
# ---------------------------------------------------------------------------


def scale_vector(robot_type: str = "habitat_nav") -> np.ndarray:
    s = ROBOT_SCALE_CONFIGS[robot_type]
    return np.array([s["x_range"], s["y_range"], s["theta_range"]], dtype=np.float64)


def normalize_waypoints(metric, robot_type: str = "habitat_nav") -> np.ndarray:
    """Metric 8x3 (x fwd m, y left m, theta CCW rad) -> normalised space the head predicts."""
    return np.asarray(metric, dtype=np.float64).reshape(-1, 3) / scale_vector(robot_type)


def denormalize_waypoints(norm, robot_type: str = "habitat_nav") -> list:
    """Same arithmetic as the official recover_absolute_waypoints (in place on lists)."""
    wps = [list(map(float, w)) for w in np.asarray(norm).reshape(-1, 3)]
    return recover_absolute_waypoints(wps, ROBOT_SCALE_CONFIGS[robot_type])


def decode_frame_bytes(data: bytes):
    """Decode an env JPEG exactly as the /act route does (base64 -> cv2 BGR -> RGB)."""
    return decode_base64_to_image(base64.b64encode(data))


def load_frame(path):
    path = str(path)
    if path.endswith(".npy"):
        return np.load(path)
    with open(path, "rb") as fh:
        img = decode_frame_bytes(fh.read())
    if img is None:
        raise ValueError(f"cannot decode frame {path}")
    return img


# ---------------------------------------------------------------------------
# History sampling with an isolated RNG, via the official functions
# ---------------------------------------------------------------------------


def sample_history(
    n: int, max_sample_size: int, rng: random.Random, mode: str = "random"
) -> list[int]:
    """Official sample_indices / sample_latest_indices, fed from ``rng`` instead of the
    process-global ``random`` state (which is swapped in and restored)."""
    if mode == "latest":
        return sample_latest_indices(n, max_sample_size)
    saved = random.getstate()
    random.setstate(rng.getstate())
    try:
        idx = sample_indices(n, max_sample_size)
        rng.setstate(random.getstate())
    finally:
        random.setstate(saved)
    return idx


# ---------------------------------------------------------------------------
# Building NavGPTVLA objects without (re)loading weights
# ---------------------------------------------------------------------------


@contextlib.contextmanager
def patched_vla_loader(loader):
    """Temporarily replace the loader NavGPTVLA.__init__ calls (module global lookup)."""
    original = vla_agent.load_from_pretrained
    vla_agent.load_from_pretrained = loader
    try:
        yield
    finally:
        vla_agent.load_from_pretrained = original


def make_agent(model, processor, cls=NavGPTVLA, frame_cache="precompute", **overrides) -> NavGPTVLA:
    """Run the real NavGPTVLA.__init__ but hand it an already-loaded (model, processor)."""
    opts = {**AGENT_OPTIONS, **overrides}
    with patched_vla_loader(lambda *a, **k: (model, processor)):
        return cls(model_path="<preloaded>", frame_cache=frame_cache, **opts)


def make_input_builder(processor, **overrides) -> NavGPTVLA:
    """A model-less agent used only for its prompt / budget / processor methods."""
    return make_agent(None, processor, frame_cache="on_demand", **overrides)


def build_model_inputs(
    builder: NavGPTVLA,
    step_images: dict,
    n_steps: int,
    instruction: str,
    index_list: list[int],
    path: str = "precompute",
) -> dict:
    """Processor inputs for one sample, through the official NavGPTVLA input code.

    ``step_images[s]`` = [front, right, back, left] RGB arrays for history step s (only the
    sampled steps are needed). This is predict_inference minus sampling and the forward:
    same PROMPT_TEMPLATE / _build_image_describe, then

    path="precompute" (what the served config uses, reverie_cfgH frame_cache: precompute):
        the official _build_input_from_cache with an empty per-step cache, so it patchifies
        exactly the (step, cam, budget) entries it needs with preprocess_with_token_limit
        (the cache only memoises that call) and encodes with processor.encode_patches.
    path="on_demand": the official _build_input_no_cache (processor(...) call).
    """
    builder.rgb_lists = [[None] * n_steps for _ in range(builder.view_num)]
    for s in index_list:
        views = step_images[s]
        for cam in range(builder.view_num):
            builder.rgb_lists[cam][s] = views[cam]
    prompt = builder.PROMPT_TEMPLATE.format(builder._build_image_describe(index_list), instruction)
    try:
        if path == "precompute":
            builder.multi_res_cache = {
                s: {c: {} for c in range(builder.view_num)} for s in index_list
            }
            data = builder._build_input_from_cache(prompt, index_list)
        elif path == "on_demand":
            data = builder._build_input_no_cache(prompt, index_list)
        else:
            raise ValueError(f"unknown input path {path!r}")
    finally:
        builder.rgb_lists = [[] for _ in range(builder.view_num)]
        builder.multi_res_cache = {}
    return {key: data[key] for key in MODEL_INPUTS}


# ---------------------------------------------------------------------------
# Model: forward identical to predict_actions, LoRA, adapters
# ---------------------------------------------------------------------------


def unwrap(model):
    """NavGPT3ForConditionalGeneration under an optional PeftModel wrapper."""
    inner = model
    if (
        hasattr(inner, "base_model")
        and hasattr(inner.base_model, "model")
        and inner.__class__.__name__.startswith("Peft")
    ):
        inner = inner.base_model.model
    return inner


def actions_forward(model, inputs: dict) -> torch.Tensor:
    """predict_actions, except the head input is cast to the head's dtype (fp32 master head
    during training). With a bf16 head this is the same computation as predict_actions."""
    inner = unwrap(model)
    hidden = inner.model(**inputs, use_cache=False).last_hidden_state[:, -1]
    head_dtype = next(inner.action_head.parameters()).dtype
    return inner.action_head(hidden.to(head_dtype))


def lora_target_regex(modules: list[str], layers: list[int] | None = None) -> str:
    """Regex (peft fullmatch) restricted to the LLM decoder layers; never the vision tower."""
    attn = [m for m in modules if m in ("q_proj", "k_proj", "v_proj", "o_proj")]
    mlp = [m for m in modules if m in ("gate_proj", "up_proj", "down_proj")]
    unknown = set(modules) - set(attn) - set(mlp)
    if unknown:
        raise ValueError(f"unknown LoRA target modules {sorted(unknown)}")
    parts = []
    if attn:
        parts.append(r"self_attn\.(?:" + "|".join(attn) + ")")
    if mlp:
        parts.append(r"mlp\.(?:" + "|".join(mlp) + ")")
    layer_re = r"\d+" if not layers else "(?:" + "|".join(str(int(i)) for i in layers) + ")"
    return r"model\.language_model\.layers\." + layer_re + r"\.(?:" + "|".join(parts) + ")"


def load_adapter_into(model, adapter_dir: str | None, merge: bool = True):
    """Base NavGPT3 model -> base + adapter (merged into the weights) + trained action head.

    Empty / None adapter_dir returns the model untouched (bitwise the official model).
    """
    if not adapter_dir:
        return model
    from peft import PeftModel
    from safetensors.torch import load_file

    adir = Path(adapter_dir)
    if not (adir / ADAPTER_WEIGHTS).exists() or not (adir / HEAD_FILE).exists():
        raise FileNotFoundError(f"{adir} must contain {ADAPTER_WEIGHTS} and {HEAD_FILE}")
    peft_model = PeftModel.from_pretrained(model, str(adir), is_trainable=False)
    model = peft_model.merge_and_unload() if merge else peft_model
    inner = unwrap(model)
    head_sd = load_file(str(adir / HEAD_FILE))
    ref = next(inner.action_head.parameters())
    head_sd = {k: v.to(device=ref.device, dtype=ref.dtype) for k, v in head_sd.items()}
    inner.action_head.load_state_dict(head_sd, strict=True)  # raises on any key mismatch
    model.eval()
    return model


def adapter_meta(adapter_dir: str | None) -> dict:
    if not adapter_dir:
        return {"adapter": None}
    adir = Path(adapter_dir)
    meta = {
        "adapter": str(adir.resolve()),
        "adapter_sha256": sha256_file(adir / ADAPTER_WEIGHTS),
        "head_sha256": sha256_file(adir / HEAD_FILE),
    }
    if (adir / META_FILE).exists():
        with open(adir / META_FILE) as fh:
            m = json.load(fh)
        meta["train_step"] = m.get("step")
        meta["data_sha256"] = m.get("data_sha256")
    return meta
