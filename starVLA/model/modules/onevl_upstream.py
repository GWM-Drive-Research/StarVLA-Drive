"""Source-ported OneVL helpers.

The functions in this module are migrated from the upstream Xiaomi OneVL
release under ``third_party/onevl`` and kept dependency-light so StarVLA CPU
smokes do not import Qwen3-VL, transformers, or safetensors unless a checkpoint
utility is explicitly used.

Primary upstream sources:

- ``third_party/onevl/infer_onevl.py``
- ``third_party/onevl/output/navsim/convert_to_eval.py``
- ``third_party/onevl_training/swift/model/models/latent_cot.py``
"""

from __future__ import annotations

import ast
import glob
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

LATENT_TOKEN = "<|latent|>"
START_LATENT_TOKEN = "<|start-latent|>"
END_LATENT_TOKEN = "<|end-latent|>"
LATENT_VIS_TOKEN = "<|latent-vis|>"
START_LATENT_VIS_TOKEN = "<|start-latent-vis|>"
END_LATENT_VIS_TOKEN = "<|end-latent-vis|>"

LATENT_SPECIAL_TOKENS = [
    START_LATENT_TOKEN,
    LATENT_TOKEN,
    END_LATENT_TOKEN,
    START_LATENT_VIS_TOKEN,
    LATENT_VIS_TOKEN,
    END_LATENT_VIS_TOKEN,
]


@dataclass(frozen=True)
class LatentCoTConfig:
    """Subset of the upstream OneVL/ms-swift latent CoT configuration."""

    c_thought: int = 2
    c_thought_visual: int = 4
    aux_model_path: str | None = None
    visual_aux_model_path: str | None = None
    explain_loss_weight: float = 1.0
    visual_explain_loss_weight: float = 0.1
    aux_visual_condition: bool = True
    visual_aux_visual_condition: bool = True
    use_separate_visual_latent_tokens: bool = True
    freeze_visual_aux_decoder: bool = False
    freeze_aux_decoder: bool = False
    freeze_main_model: bool = False
    latent_ce_loss: bool = True
    latent_use_all_subtokens: bool = True
    tokens_as_special: bool = True
    use_original_vocab: bool = True


def onevl_latent_prefix(config: LatentCoTConfig | None = None) -> str:
    """Return the exact visual+text latent prefix used by OneVL training."""

    active = config or LatentCoTConfig()
    visual = (
        START_LATENT_VIS_TOKEN
        + (LATENT_VIS_TOKEN * active.c_thought_visual)
        + END_LATENT_VIS_TOKEN
    )
    language = START_LATENT_TOKEN + (LATENT_TOKEN * active.c_thought) + END_LATENT_TOKEN
    return visual + language


# Ported from third_party/onevl/infer_onevl.py.
def parse_gt_waypoints(gt_str):
    if not gt_str or not isinstance(gt_str, str):
        return []
    s = gt_str.strip()
    if not s:
        return []
    try:
        data = ast.literal_eval(s)
    except (SyntaxError, ValueError):
        try:
            data = ast.literal_eval("[" + s + "]")
        except (SyntaxError, ValueError):
            return []
    if not data:
        return []
    if isinstance(data[0], (int, float)):
        return [list(data)]
    return [list(p) for p in data]


# Ported from third_party/onevl/infer_onevl.py.
def format_gt_prefix_points(points):
    parts = []
    for p in points:
        inner = ", ".join(
            str(int(x)) if isinstance(x, float) and x == int(x) else str(x)
            for x in p
        )
        parts.append(f"[{inner}]")
    return ", ".join(parts) + ","


# Ported from third_party/onevl/infer_onevl.py.
def _get_latent_pattern_ids(tokenizer):
    def _single_id(text):
        enc = tokenizer.encode(text, add_special_tokens=False)
        return enc[0] if len(enc) == 1 else None

    return {
        "latent_keyword_id": _single_id("latent"),
        "pipe_id": _single_id("|"),
        "vis_suffix_id": _single_id("-vis"),
    }


# Ported from third_party/onevl/infer_onevl.py.
def _get_marker_component_ids(tokenizer):
    texts = ["<", ">", "|", "><", "latent", "start", "end", "-lat", "ent", "-vis"]
    ids = set()
    for text in texts:
        enc = tokenizer.encode(text, add_special_tokens=False)
        if len(enc) == 1:
            ids.add(enc[0])
    return ids


# Ported from third_party/onevl/infer_onevl.py.
def _find_latent_keyword_positions(ids_list, latent_keyword_id, pipe_id):
    positions = []
    n = len(ids_list)
    for i in range(1, n - 1):
        if ids_list[i] == latent_keyword_id and ids_list[i - 1] == pipe_id and ids_list[i + 1] == pipe_id:
            positions.append(i)
    return positions


# Ported from third_party/onevl/infer_onevl.py.
def _find_visual_latent_keyword_positions(ids_list, latent_keyword_id, pipe_id, vis_suffix_id):
    if vis_suffix_id is None:
        return []
    positions = []
    n = len(ids_list)
    for i in range(1, n - 1):
        if ids_list[i] == latent_keyword_id and ids_list[i - 1] == pipe_id and ids_list[i + 1] == vis_suffix_id:
            positions.append(i)
    return positions


# Ported from third_party/onevl/infer_onevl.py.
def _find_text_latent_block_start(ids_list, pipe_id, vis_suffix_id, tokenizer):
    def _first_id(text):
        enc = tokenizer.encode(text, add_special_tokens=False)
        return enc[0] if len(enc) == 1 else None

    start_id = _first_id("start")
    neglat_id = _first_id("-lat")
    ent_id = _first_id("ent")
    if start_id is None or neglat_id is None or ent_id is None:
        return len(ids_list)
    n = len(ids_list)
    for i in range(1, n - 4):
        if (
            ids_list[i] == pipe_id
            and ids_list[i + 1] == start_id
            and ids_list[i + 2] == neglat_id
            and ids_list[i + 3] == ent_id
            and ids_list[i + 4] == pipe_id
            and ids_list[i - 1] != vis_suffix_id
        ):
            return i
    return len(ids_list)


# Ported from third_party/onevl/infer_onevl.py.
def _expand_keyword_positions_with_stop(ids_list, keyword_positions, marker_component_ids, stop_before):
    stop_set = set(stop_before)
    all_positions = []
    used = set()
    for kw_pos in keyword_positions:
        start = kw_pos
        while (
            start > 0
            and (start - 1) not in stop_set
            and ids_list[start - 1] in marker_component_ids
            and (start - 1) not in used
        ):
            start -= 1
        end = kw_pos
        n = len(ids_list)
        while (
            end < n - 1
            and (end + 1) not in stop_set
            and ids_list[end + 1] in marker_component_ids
            and (end + 1) not in used
        ):
            end += 1
        for p in range(start, end + 1):
            if p not in used:
                all_positions.append(p)
                used.add(p)
    return all_positions


# Ported from third_party/onevl/infer_onevl.py.
def compute_inference_latent_positions(input_ids_single, tokenizer, pattern_ids, marker_component_ids):
    """Return text and visual latent positions for one tokenized sequence."""

    ids_list = input_ids_single.tolist() if hasattr(input_ids_single, "tolist") else input_ids_single
    lkw = pattern_ids["latent_keyword_id"]
    pipe = pattern_ids["pipe_id"]
    vis_suffix_id = pattern_ids.get("vis_suffix_id")

    text_kw = _find_latent_keyword_positions(ids_list, lkw, pipe)
    vis_kw = _find_visual_latent_keyword_positions(ids_list, lkw, pipe, vis_suffix_id) if vis_suffix_id else []

    text_block_start = _find_text_latent_block_start(ids_list, pipe, vis_suffix_id, tokenizer)
    stop_txt = set(text_kw)
    vis_pos_full = (
        _expand_keyword_positions_with_stop(ids_list, vis_kw, marker_component_ids, stop_txt)
        if vis_kw
        else []
    )
    vis_pos = [p for p in vis_pos_full if p < text_block_start]
    text_pos = _expand_keyword_positions_with_stop(ids_list, text_kw, marker_component_ids, vis_pos)
    text_pos = [p for p in text_pos if p >= text_block_start]
    return text_pos, vis_pos


# Ported from third_party/onevl/output/navsim/convert_to_eval.py.
def response_to_traj(resp: str):
    """Parse a OneVL string trajectory response into ``list[list[float]]``."""

    if not isinstance(resp, str):
        return None

    s = resp.strip().replace("\n", " ")
    if s.startswith(">["):
        s = s[1:]

    for tag in [
        "<answer>",
        "</answer>",
        "<|im_end|>",
        "<|start-latent|>",
        "<|latent|>",
        "<|end-latent|>",
        "<|start-latent-vis|>",
        "<|end-latent-vis|>",
        "<|latent-vis|>",
        "<|im_end|>",
        "\n",
    ]:
        s = s.replace(tag, "")
    try:
        try:
            arr = json.loads("[" + s + "]")
            return [[float(v) for v in point] for point in arr]
        except Exception:
            arr = json.loads("[[" + s + "]")
            return [[float(v) for v in point] for point in arr]
    except Exception:
        return None


# Ported from third_party/onevl/infer_onevl.py, with lazy safetensors import.
def collect_state_dict_from_safetensors(ckpt_dir, prefix):
    from safetensors.torch import load_file

    result = {}
    for sf in sorted(glob.glob(os.path.join(ckpt_dir, "*.safetensors"))):
        sd = load_file(sf)
        for k, v in sd.items():
            if k.startswith(prefix):
                result[k[len(prefix) :]] = v
    return result


# Ported from third_party/onevl/infer_onevl.py.
class FloatMLPHead(nn.Module):
    """MLP head that predicts float coordinates from a single hidden state."""

    def __init__(self, hidden_size, output_dim=24):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.GELU(),
            nn.Linear(hidden_size, hidden_size // 2),
            nn.GELU(),
            nn.Linear(hidden_size // 2, output_dim),
        )

    def forward(self, hidden_state):
        return self.net(hidden_state.to(self.net[0].weight.dtype))


# Ported from third_party/onevl/infer_onevl.py.
def find_float_head_position_infer(ids_list, tokenizer, latent_positions):
    answer_enc = tokenizer.encode("answer", add_special_tokens=False)
    if not answer_enc:
        return None
    answer_id = answer_enc[0]
    last_latent = max(latent_positions) if latent_positions else 0
    for i in range(last_latent + 1, len(ids_list)):
        if ids_list[i] == answer_id:
            return i - 1 if i > 0 else i
    return None


@torch.no_grad()
def predict_float_with_head(float_head, input_ids, hidden_states, tokenizer, text_positions_list, output_dim=24):
    """Run OneVL's MLP float head on the answer-anchor hidden state."""

    last_hidden = hidden_states[-1]
    batch_size = input_ids.size(0)
    results = []
    for b in range(batch_size):
        positions = text_positions_list[b]
        ids_list = input_ids[b].tolist()
        pos = find_float_head_position_infer(ids_list, tokenizer, positions)
        if pos is None:
            results.append(None)
            continue
        vec = float_head(last_hidden[b, pos]).float().cpu().view(-1).tolist()
        pts = []
        for i in range(0, min(output_dim, len(vec)) - 2, 3):
            pts.append([float(vec[i]), float(vec[i + 1]), float(vec[i + 2])])
        results.append(pts)
    return results


def expected_upstream_paths(repo_root: str | Path = ".") -> dict[str, Path]:
    """Return the source paths expected for a OneVL migration checkout."""

    root = Path(repo_root)
    return {
        "inference_repo": root / "third_party" / "onevl",
        "training_repo": root / "third_party" / "onevl_training",
        "inference_script": root / "third_party" / "onevl" / "infer_onevl.py",
        "navsim_converter": root / "third_party" / "onevl" / "output" / "navsim" / "convert_to_eval.py",
        "latent_cot_patch": root / "third_party" / "onevl_training" / "swift" / "model" / "models" / "latent_cot.py",
        "latent_cot_template": root / "third_party" / "onevl_training" / "swift" / "template" / "templates" / "qwen.py",
        "latent_cot_loss": root / "third_party" / "onevl_training" / "swift" / "loss" / "latent_cot.py",
    }
