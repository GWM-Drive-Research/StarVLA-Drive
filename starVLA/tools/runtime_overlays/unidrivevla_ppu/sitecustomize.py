"""Runtime overlay for running upstream UniDriveVLA on the DWC PPU stack.

This file is loaded through ``PYTHONPATH`` before upstream UniDriveVLA modules
are imported. It does not change UniDriveVLA architecture, losses, or dataset
logic; it only carries runtime compatibility shims for the target PPU image.
"""

from __future__ import annotations

import os
import builtins
import math
import sys
import types
import typing
from collections import defaultdict


try:
    import numpy as np
except ModuleNotFoundError:
    np = None


if np is not None:
    for _name, _value in {
        "bool": bool,
        "float": float,
        "int": int,
    }.items():
        if not hasattr(np, _name):
            setattr(np, _name, _value)


for _name in ("Any", "Dict", "List", "Tuple"):
    if not hasattr(builtins, _name):
        setattr(builtins, _name, getattr(typing, _name))


if os.environ.get("STARVLA_UNIDRIVEVLA_DISABLE_TORCH_COMPILE", "0") == "1":
    import torch

    def _compile_identity(fn=None, *args, **kwargs):
        if fn is None:
            return lambda real_fn: real_fn
        return fn

    torch.compile = _compile_identity


def _install_pure_torch_lora() -> None:
    import peft
    import torch
    from torch import nn

    class _LoRALinear(nn.Module):
        def __init__(self, base: nn.Linear, r: int, alpha: float, dropout: float):
            super().__init__()
            self.base = base
            for param in self.base.parameters():
                param.requires_grad = False
            self.lora_A = nn.Linear(base.in_features, r, bias=False)
            self.lora_B = nn.Linear(r, base.out_features, bias=False)
            self.dropout = nn.Dropout(dropout)
            self.scaling = float(alpha) / float(r)
            nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
            nn.init.zeros_(self.lora_B.weight)

        @property
        def weight(self):
            return self.base.weight

        @property
        def bias(self):
            return self.base.bias

        @property
        def in_features(self) -> int:
            return self.base.in_features

        @property
        def out_features(self) -> int:
            return self.base.out_features

        def forward(self, x):
            return self.base(x) + self.lora_B(self.lora_A(self.dropout(x))) * self.scaling

        def merged_linear(self) -> nn.Linear:
            merged = nn.Linear(
                self.base.in_features,
                self.base.out_features,
                bias=self.base.bias is not None,
                device=self.base.weight.device,
                dtype=self.base.weight.dtype,
            )
            merged.weight.data.copy_(self.base.weight.data)
            if self.base.bias is not None:
                merged.bias.data.copy_(self.base.bias.data)
            delta = self.lora_B.weight @ self.lora_A.weight
            merged.weight.data.add_(delta.to(merged.weight.dtype) * self.scaling)
            return merged

    def _replace_lora_modules(module: nn.Module, target_names: set[str], r: int, alpha: float, dropout: float) -> None:
        for child_name, child in list(module.named_children()):
            if child_name in target_names and isinstance(child, nn.Linear):
                setattr(module, child_name, _LoRALinear(child, r, alpha, dropout))
            else:
                _replace_lora_modules(child, target_names, r, alpha, dropout)

    def _merge_lora_modules(module: nn.Module) -> None:
        for child_name, child in list(module.named_children()):
            if isinstance(child, _LoRALinear):
                setattr(module, child_name, child.merged_linear())
            else:
                _merge_lora_modules(child)

    def _print_trainable_parameters(self) -> None:
        trainable = sum(param.numel() for param in self.parameters() if param.requires_grad)
        total = sum(param.numel() for param in self.parameters())
        pct = 100.0 * trainable / total if total else 0.0
        print(f"trainable params: {trainable:,} || all params: {total:,} || trainable%: {pct:.4f}")

    def _merge_and_unload(self):
        _merge_lora_modules(self)
        return self

    def _get_peft_model(model, peft_config, *args, **kwargs):
        for param in model.parameters():
            param.requires_grad = False
        target_modules = set(getattr(peft_config, "target_modules", []) or [])
        r = int(getattr(peft_config, "r"))
        alpha = float(getattr(peft_config, "lora_alpha", r))
        dropout = float(getattr(peft_config, "lora_dropout", 0.0))
        _replace_lora_modules(model, target_modules, r, alpha, dropout)
        model.print_trainable_parameters = types.MethodType(_print_trainable_parameters, model)
        model.merge_and_unload = types.MethodType(_merge_and_unload, model)
        return model

    peft.get_peft_model = _get_peft_model


if os.environ.get("STARVLA_UNIDRIVEVLA_USE_PURE_TORCH_LORA", "0") == "1":
    _install_pure_torch_lora()


def _install_mmcv_dist_timeout_patch() -> None:
    import datetime

    import torch
    from torch import distributed as dist

    import mmcv.runner.dist_utils as dist_utils

    def _patched_init_dist_pytorch(backend: str, **kwargs) -> None:
        rank = int(os.environ["RANK"])
        num_gpus = torch.cuda.device_count()
        torch.cuda.set_device(rank % num_gpus)
        timeout = kwargs.pop(
            "timeout",
            datetime.timedelta(seconds=int(os.environ.get("TORCH_DIST_TIMEOUT", 7200))),
        )
        dist.init_process_group(backend=backend, timeout=timeout, **kwargs)

    dist_utils._init_dist_pytorch = _patched_init_dist_pytorch


if os.environ.get("STARVLA_UNIDRIVEVLA_PATCH_MMCV_DIST_TIMEOUT", "0") == "1":
    _install_mmcv_dist_timeout_patch()


def _install_transformers_fast_tokenizer_typo_patch() -> None:
    from transformers.tokenization_utils_fast import PreTrainedTokenizerFast

    original = PreTrainedTokenizerFast._convert_encoding
    if getattr(original, "_starvla_encoding_dict_patch", False):
        return

    def _patched_convert_encoding(
        self,
        encoding,
        return_token_type_ids=None,
        return_attention_mask=None,
        return_overflowing_tokens=False,
        return_special_tokens_mask=False,
        return_offsets_mapping=False,
        return_length=False,
        verbose=True,
    ):
        if return_token_type_ids is None:
            return_token_type_ids = "token_type_ids" in self.model_input_names
        if return_attention_mask is None:
            return_attention_mask = "attention_mask" in self.model_input_names

        if return_overflowing_tokens and encoding.overflowing is not None:
            encodings = [encoding] + encoding.overflowing
        else:
            encodings = [encoding]

        encoding_dict = defaultdict(list)
        for item in encodings:
            encoding_dict["input_ids"].append(item.ids)
            if return_token_type_ids:
                encoding_dict["token_type_ids"].append(item.type_ids)
            if return_attention_mask:
                encoding_dict["attention_mask"].append(item.attention_mask)
            if return_special_tokens_mask:
                encoding_dict["special_tokens_mask"].append(item.special_tokens_mask)
            if return_offsets_mapping:
                encoding_dict["offset_mapping"].append(item.offsets)
            if return_length:
                encoding_dict["length"].append(len(item.ids))

        return encoding_dict, encodings

    _patched_convert_encoding._starvla_encoding_dict_patch = True
    PreTrainedTokenizerFast._convert_encoding = _patched_convert_encoding


if os.environ.get("STARVLA_UNIDRIVEVLA_PATCH_TRANSFORMERS_FAST_TOKENIZER", "0") == "1":
    _install_transformers_fast_tokenizer_typo_patch()


def _install_unidrivevla_lm_unwrap_patch() -> None:
    target_module = "projects.mmdet3d_plugin.unidrivevla.dense_heads.unidrivevla_vlm_qwenvl3"
    original_import = builtins.__import__

    def _patch_module() -> None:
        module = sys.modules.get(target_module)
        if module is None or getattr(module, "_starvla_lm_unwrap_patch", False):
            return

        def _unwrap_lm(language_model):
            base_model = getattr(language_model, "base_model", None)
            if base_model is not None and hasattr(base_model, "model"):
                return base_model.model
            nested_model = getattr(language_model, "model", None)
            if nested_model is not None:
                return nested_model
            return language_model

        module._unwrap_lm = _unwrap_lm
        module._starvla_lm_unwrap_patch = True

    def _patched_import(name, globals=None, locals=None, fromlist=(), level=0):
        module = original_import(name, globals, locals, fromlist, level)
        if name == target_module or name.startswith("projects.mmdet3d_plugin"):
            _patch_module()
        return module

    if getattr(original_import, "_starvla_lm_unwrap_import_patch", False):
        _patch_module()
        return

    _patched_import._starvla_lm_unwrap_import_patch = True
    builtins.__import__ = _patched_import
    _patch_module()


if os.environ.get("STARVLA_UNIDRIVEVLA_PATCH_UNWRAP_LM", "0") == "1":
    _install_unidrivevla_lm_unwrap_patch()
