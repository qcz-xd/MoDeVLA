# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from dataclasses import dataclass, field
import importlib
import logging
import math
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
from huggingface_hub import snapshot_download
from huggingface_hub.errors import HFValidationError, RepositoryNotFoundError

from peft import LoraConfig, get_peft_model


# Transformers imports
from transformers import AutoConfig, AutoModel, AutoTokenizer, PretrainedConfig, PreTrainedModel
from transformers.feature_extraction_utils import BatchFeature

import tree


from lerobot.policies.modevla.action_head.flow_matching_action_head import (
    FlowmatchingActionHead,
    FlowmatchingActionHeadConfig,
)
from lerobot.policies.modevla.tr import TRContext, TRTokenRouter
from lerobot.policies.utils import log_model_loading_keys

# Defaults for InternVL3 backbone
DEFAULT_INTERNVL3_MODEL = "OpenGVLab/InternVL3-1B"
DEFAULT_TOKENIZER_ASSETS_REPO = "OpenGVLab/InternVL3-1B"

SCALE_PRESETS = {
    "large": {
        "project_to_dim": 1536,
        "input_embedding_dim": 1536,
        "backbone_embedding_dim": 1536,
        "vl_projection_hidden_dim": 1024,
        "hidden_size": 1024,
        "vl_self_attention_cfg": {
            "num_attention_heads": 8,
            "attention_head_dim": 64,
            "num_layers": 2,
            "dropout": 0.0,
            "max_num_positional_embeddings": 1024,
            "interleave_self_attention": False,
        },
        "diffusion_model_cfg": {
            "num_attention_heads": 8,
            "attention_head_dim": 64,
        },
    },
    "medium": {
        "project_to_dim": 768,
        "input_embedding_dim": 768,
        "backbone_embedding_dim": 768,
        "vl_projection_hidden_dim": 512,
        "hidden_size": 512,
        "vl_self_attention_cfg": {
            "num_attention_heads": 8,
            "attention_head_dim": 32,
            "num_layers": 2,
            "dropout": 0.0,
            "max_num_positional_embeddings": 1024,
            "interleave_self_attention": False,
        },
        "diffusion_model_cfg": {
            "num_attention_heads": 8,
            "attention_head_dim": 32,
        },
    },
    "tiny": {
        "project_to_dim": 384,
        "input_embedding_dim": 384,
        "backbone_embedding_dim": 384,
        "vl_projection_hidden_dim": 256,
        "hidden_size": 256,
        "vl_self_attention_cfg": {
            "num_attention_heads": 4,
            "attention_head_dim": 32,
            "num_layers": 2,
            "dropout": 0.0,
            "max_num_positional_embeddings": 1024,
            "interleave_self_attention": False,
        },
        "diffusion_model_cfg": {
            "num_attention_heads": 4,
            "attention_head_dim": 32,
        },
    },
}


class InternVL3Backbone(nn.Module):
    def __init__(
        self,
        model_path: str = DEFAULT_INTERNVL3_MODEL,
        tokenizer_assets_repo: str = DEFAULT_TOKENIZER_ASSETS_REPO,
        tune_llm: bool = False,
        tune_visual: bool = False,
        use_flash_attention: bool = False,
        load_bf16: bool = False,
        project_to_dim: int = 768,
        lora_rank: int = 0,
        lora_alpha: int = 16,
        lora_dropout: float = 0.1,
        lora_full_model: bool = False,
        tr_cfg: dict | None = None,
        mor_cfg: dict | None = None,
    ):
        """
        Lightweight wrapper around InternVL3 base model to emit backbone_features/attention_mask.
        We keep a projection to 768 (1/2 of the original 1536) so the action head dimensions remain unchanged.
        """
        super().__init__()
        if AutoModel is None or AutoTokenizer is None:
            raise ImportError("transformers is required for InternVL3Backbone")

        self.model_path = model_path
        self.tokenizer_assets_repo = tokenizer_assets_repo
        torch_dtype = self._resolve_torch_dtype(load_bf16)
        tokenizer_path = tokenizer_assets_repo or model_path
        self.tokenizer = AutoTokenizer.from_pretrained(
            tokenizer_path,
            trust_remote_code=True,
            use_fast=False,
            fix_mistral_regex=True,
        )
        if hasattr(self.tokenizer, "padding_side"):
            self.tokenizer.padding_side = "left"

        if tr_cfg is None:
            tr_cfg = mor_cfg
        self.tr_cfg = tr_cfg or {}
        self.tr_enabled = bool(self.tr_cfg.get("enable", False))
        self.tr_context = TRContext() if self.tr_enabled else None
        self.tr_layer = None

        load_from_config = self.tr_enabled and self._checkpoint_has_tr_keys(Path(model_path))
        if load_from_config:
            logging.info("[MODEVLA] Detected TR weights; initializing backbone from config only.")
            try:
                model_config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
            except Exception as exc:  # noqa: BLE001
                raise ValueError("Failed to load config for TR checkpoint.") from exc
            try:
                self.model = AutoModel.from_config(model_config, trust_remote_code=True)
            except TypeError:
                self.model = AutoModel.from_config(model_config)
        else:
            self.model = AutoModel.from_pretrained(
                model_path,
                trust_remote_code=True,
                torch_dtype=torch_dtype,
                low_cpu_mem_usage=True,
            )
        self.model.eval()

        self.IMG_START_TOKEN = "<img>"
        self.IMG_END_TOKEN = "</img>"
        self.IMG_CONTEXT_TOKEN = "<IMG_CONTEXT>"
        self.model.img_context_token_id = self.tokenizer.convert_tokens_to_ids(self.IMG_CONTEXT_TOKEN)

        self.get_conv_template = self._resolve_get_conv_template()
        self.hidden_size = self._resolve_hidden_size()
        self.project = nn.Linear(self.hidden_size, project_to_dim) if project_to_dim is not None else nn.Identity()

        self.tune_llm = tune_llm
        self.tune_visual = tune_visual
        self.use_lora = lora_rank is not None and lora_rank > 0
        if self.use_lora:
            if LoraConfig is None or get_peft_model is None:
                raise ImportError("peft is required for LoRA fine-tuning but is not installed.")
            target_modules = ["q_proj", "k_proj", "v_proj", "o_proj"]
            if lora_full_model:
                target_modules += ["up_proj", "gate_proj", "down_proj"]
            lora_config = LoraConfig(
                r=lora_rank,
                lora_alpha=lora_alpha,
                lora_dropout=lora_dropout,
                target_modules=target_modules,
                bias="none",
                task_type="CAUSAL_LM",
            )
            if hasattr(self.model, "language_model"):
                self.model.language_model = get_peft_model(self.model.language_model, lora_config)
            else:
                self.model = get_peft_model(self.model, lora_config)

        if self.tr_enabled:
            self._maybe_enable_tr()
            self._maybe_reload_tr_weights()

        self.set_trainable_parameters()

    def _resolve_torch_dtype(self, load_bf16: bool) -> torch.dtype:
        if torch.cuda.is_available():
            if load_bf16 and torch.cuda.get_device_capability(0)[0] >= 8:
                return torch.bfloat16
            return torch.float16
        return torch.float32

    def _checkpoint_has_tr_keys(self, model_dir: Path) -> bool:
        if not model_dir.exists():
            return False

        def _has_tr_keys(keys) -> bool:
            return any(
                ".block_list." in key or "router_bias" in key or ".router." in key for key in keys
            )

        shard_index = model_dir / "model.safetensors.index.json"
        if shard_index.exists():
            try:
                import json

                with shard_index.open("r", encoding="utf-8") as index_file:
                    index_payload = json.load(index_file)
                weight_map = index_payload.get("weight_map", {})
                return _has_tr_keys(weight_map.keys())
            except Exception:  # noqa: BLE001
                return False

        safetensors_path = model_dir / "model.safetensors"
        if safetensors_path.exists():
            try:
                from safetensors import safe_open
            except Exception:  # noqa: BLE001
                return False
            try:
                with safe_open(str(safetensors_path), framework="pt", device="cpu") as handle:
                    return _has_tr_keys(handle.keys())
            except Exception:  # noqa: BLE001
                return False

        pytorch_path = model_dir / "pytorch_model.bin"
        if pytorch_path.exists():
            try:
                state_dict = torch.load(str(pytorch_path), map_location="cpu")
            except Exception:  # noqa: BLE001
                return False
            return _has_tr_keys(state_dict.keys())
        return False

    def _resolve_hidden_size(self) -> int:
        config = getattr(self.model, "config", None)
        if config is not None:
            for candidate in (
                getattr(config, "hidden_size", None),
                getattr(getattr(config, "llm_config", None), "hidden_size", None),
                getattr(getattr(config, "text_config", None), "hidden_size", None),
            ):
                if isinstance(candidate, int) and candidate > 0:
                    return candidate
        try:
            return int(self.model.get_input_embeddings().weight.shape[1])
        except Exception as exc:
            raise ValueError("Unable to infer hidden size for InternVL3 model.") from exc

    def _resolve_get_conv_template(self):
        model_mod = self.model.__class__.__module__
        pkg = model_mod.rsplit(".", 1)[0]
        try:
            conv_mod = importlib.import_module(pkg + ".conversation")
            return getattr(conv_mod, "get_conv_template")
        except ModuleNotFoundError as exc:
            raise ModuleNotFoundError(
                "Missing conversation module for InternVL3. "
                f"Got model module '{model_mod}'. "
                "This usually means the VLM checkpoint was saved from the wrong base model "
                "(e.g., Qwen2 without InternVL3 remote code). "
                "Re-save the VLM using InternVL3 (after merging LoRA), or point to the original "
                "InternVL3 repo path."
            ) from exc

    def _get_call_model(self):
        model = self.model
        if getattr(model, "peft_config", None) is not None:
            return getattr(model, "base_model", model)
        return model

    def _get_embed_tokens(self) -> nn.Module:
        language_model = self._get_language_model()
        if hasattr(language_model, "get_input_embeddings"):
            embed = language_model.get_input_embeddings()
            if embed is not None:
                return embed
        base_model, _ = self._get_llm_layers()
        embed_tokens = getattr(base_model, "embed_tokens", None)
        if embed_tokens is None:
            raise ValueError("Unable to resolve embedding layer for InternVL3 language model.")
        return embed_tokens

    def _build_inputs_embeds(
        self,
        input_ids: torch.Tensor,
        pixel_values: Optional[torch.Tensor],
        image_flags: Optional[torch.Tensor],
    ) -> torch.Tensor:
        embed_tokens = self._get_embed_tokens()
        input_embeds = embed_tokens(input_ids).clone()
        if pixel_values is None:
            return input_embeds

        core_model = self.model
        if not hasattr(core_model, "extract_feature"):
            base_candidate = getattr(self.model, "base_model", None)
            if base_candidate is None or not hasattr(base_candidate, "extract_feature"):
                return input_embeds
            core_model = base_candidate

        target_dtype = input_embeds.dtype
        pixel_values = pixel_values.to(dtype=target_dtype)
        vit_embeds = core_model.extract_feature(pixel_values)
        vit_embeds = vit_embeds.to(dtype=target_dtype)
        if image_flags is not None:
            image_flags = image_flags.squeeze(-1)
            vit_embeds = vit_embeds[image_flags == 1]

        img_id = getattr(self.model, "img_context_token_id", None)
        if img_id is None:
            return input_embeds

        bsz, seq_len, hidden_size = input_embeds.shape
        flat = input_embeds.view(bsz * seq_len, hidden_size)
        selected = input_ids.reshape(-1) == img_id
        try:
            flat[selected] = flat[selected] * 0.0 + vit_embeds.reshape(-1, hidden_size)
        except Exception:
            vit_flat = vit_embeds.reshape(-1, hidden_size)
            n_token = min(int(selected.sum().item()), vit_flat.size(0))
            flat[selected][:n_token] = flat[selected][:n_token] * 0.0 + vit_flat[:n_token]
        return flat.view(bsz, seq_len, hidden_size)

    def _compute_position_ids(self, attention_mask: torch.Tensor) -> torch.Tensor:
        position_ids = attention_mask.long().cumsum(-1) - 1
        position_ids = position_ids.masked_fill(attention_mask == 0, 0)
        return position_ids

    def _forward_language_model(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor],
        pixel_values: Optional[torch.Tensor],
        image_flags: Optional[torch.Tensor],
        position_ids: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids, dtype=torch.long)
        if position_ids is None:
            position_ids = self._compute_position_ids(attention_mask)
        inputs_embeds = self._build_inputs_embeds(input_ids, pixel_values, image_flags)

        base_model, _ = self._get_llm_layers()
        outputs = base_model(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            position_ids=position_ids,
            use_cache=False,
            output_attentions=False,
            output_hidden_states=False,
            return_dict=True,
        )
        hidden = outputs[0] if isinstance(outputs, (tuple, list)) else outputs.last_hidden_state
        return hidden, attention_mask

    def _maybe_reload_tr_weights(self) -> None:
        if not self.tr_enabled:
            return
        model_dir = Path(self.model_path) if self.model_path else None
        if model_dir is None or not model_dir.exists():
            return

        safetensors_path = model_dir / "model.safetensors"
        pytorch_path = model_dir / "pytorch_model.bin"
        shard_index = model_dir / "model.safetensors.index.json"

        def _has_tr_keys(keys) -> bool:
            return any(
                ".block_list." in key or "router_bias" in key or ".router." in key for key in keys
            )

        if safetensors_path.exists():
            try:
                from safetensors.torch import load_file as load_file_as_safetensor
            except Exception as exc:  # noqa: BLE001
                logging.warning("[MODEVLA] Failed to import safetensors loader: %s", exc)
                return
            state_dict = load_file_as_safetensor(str(safetensors_path))
            if not _has_tr_keys(state_dict.keys()):
                logging.info("[MODEVLA] No TR weights found in VLM checkpoint; skip TR reload.")
                return
            missing, unexpected = self.model.load_state_dict(state_dict, strict=False)
            log_model_loading_keys(missing, unexpected)
            logging.info("[MODEVLA] Reloaded VLM weights to populate TR parameters.")
            return

        if shard_index.exists():
            try:
                from transformers.modeling_utils import load_sharded_checkpoint
            except Exception as exc:  # noqa: BLE001
                logging.warning("[MODEVLA] Failed to import sharded checkpoint loader: %s", exc)
                return
            try:
                import json

                with shard_index.open("r", encoding="utf-8") as index_file:
                    index_payload = json.load(index_file)
                weight_map = index_payload.get("weight_map", {})
                if weight_map and not _has_tr_keys(weight_map.keys()):
                    logging.info("[MODEVLA] No TR weights found in sharded VLM checkpoint; skip TR reload.")
                    return
            except Exception as exc:  # noqa: BLE001
                logging.warning("[MODEVLA] Failed to inspect shard index: %s", exc)
            try:
                load_sharded_checkpoint(self.model, str(model_dir), strict=False)
                logging.info("[MODEVLA] Reloaded sharded VLM weights to populate TR parameters.")
            except Exception as exc:  # noqa: BLE001
                logging.warning("[MODEVLA] Failed to reload sharded VLM weights: %s", exc)
            return

        if pytorch_path.exists():
            state_dict = torch.load(str(pytorch_path), map_location="cpu")
            if not _has_tr_keys(state_dict.keys()):
                logging.info("[MODEVLA] No TR weights found in VLM checkpoint; skip TR reload.")
                return
            missing, unexpected = self.model.load_state_dict(state_dict, strict=False)
            log_model_loading_keys(missing, unexpected)
            logging.info("[MODEVLA] Reloaded VLM weights (bin) to populate TR parameters.")

    def set_trainable_parameters(self, tune_visual=False, tune_llm=False):
        self.tune_visual, self.tune_llm = tune_visual, tune_llm
        if self.tune_llm != self.tune_visual:
            raise ValueError(
                "Fine-tuning only one of LLM and visual tower is not supported."
            )
        
        for p in self.parameters():
            p.requires_grad = True
        if not self.tune_llm and not self.tune_visual:
            for name, p in self.model.named_parameters():
                if self.use_lora and "lora_" in name:
                    p.requires_grad = True
                else:
                    p.requires_grad = False
            if self.use_lora:
                logging.info("Tune backbone llm/visual: LoRA")
            else:
                logging.info("Tune backbone llm/visual: %s/%s", self.tune_llm, self.tune_visual)
        if self.tr_enabled and self.tr_layer is not None:
            freeze_router = bool(self.tr_cfg.get("freeze_router", False))
            for p in self.tr_layer.router.parameters():
                p.requires_grad = not freeze_router

    def set_frozen_modules_to_eval_mode(self):
        if not (self.tune_llm or self.tune_visual):
            self.model.eval()
            if self.tr_enabled and self.tr_layer is not None:
                self.tr_layer.train(self.training)
                for block in self.tr_layer.block_list:
                    for blk in block:
                        blk.eval()
        elif self.tr_enabled and self.tr_layer is not None:
            self.tr_layer.train(self.training)

    def _get_language_model(self):
        return getattr(self.model, "language_model", self.model)

    def _get_llm_layers(self):
        language_model = self._get_language_model()
        base_model = language_model
        if hasattr(base_model, "base_model"):
            base_model = base_model.base_model
        if hasattr(base_model, "model"):
            base_model = base_model.model
        layers = getattr(base_model, "layers", None)
        if isinstance(layers, nn.ModuleList):
            return base_model, layers
        raise ValueError("Unable to locate LLM layers in InternVL3 language model.")

    def _maybe_enable_tr(self):
        base_model, layers = self._get_llm_layers()
        num_layers = len(layers)
        group_size = int(self.tr_cfg.get("group_size", 4))
        if num_layers % group_size != 0:
            raise ValueError(
                f"LLM layers ({num_layers}) must be divisible by group_size ({group_size})."
            )
        num_groups = num_layers // group_size
        if "num_routes" not in self.tr_cfg:
            self.tr_cfg["num_routes"] = num_groups
        elif int(self.tr_cfg["num_routes"]) != num_groups:
            raise ValueError(
                f"num_routes ({self.tr_cfg['num_routes']}) does not match grouped layers ({num_groups})."
            )

        block_list = nn.ModuleList(
            [
                nn.ModuleList(
                    [layers[layer_idx + grp_idx * group_size] for layer_idx in range(group_size)]
                )
                for grp_idx in range(num_groups)
            ]
        )

        tr_layer = TRTokenRouter(
            config=self._get_language_model().config,
            block_list=block_list,
            tr_cfg=self.tr_cfg,
            tr_context=self.tr_context,
            llm_model=base_model,
        )
        base_model.layers = nn.ModuleList([tr_layer])
        self.tr_layer = tr_layer

    def _set_tr_context(self, input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor]):
        if not self.tr_enabled or self.tr_context is None:
            return
        img_id = getattr(self.model, "img_context_token_id", None)
        if img_id is None:
            return
        vision_mask = input_ids == img_id
        if attention_mask is not None:
            text_mask = attention_mask.to(dtype=torch.bool) & ~vision_mask
        else:
            text_mask = ~vision_mask
        self.tr_context.vision_mask = vision_mask
        self.tr_context.text_mask = text_mask

    def prepare_input(self, batch: dict) -> BatchFeature:
        if "internvl3_inputs" in batch:
            return BatchFeature(data={"internvl3_inputs": batch["internvl3_inputs"]})

        keep_keys = [
            "input_ids",
            "attention_mask",
            "pixel_values",
            "image_flags",
        ]
        filtered_batch = {k: v for k, v in batch.items() if k in keep_keys and v is not None}
        return BatchFeature(data=filtered_batch)

    def _build_query(self, text: str, num_patches_list: list[int]) -> str:
        text = "" if text is None else str(text)
        if len(num_patches_list) == 0:
            question = text
        elif len(num_patches_list) == 1:
            question = f"<image>\n{text}"
        else:
            prefix = "".join([f"Image-{i + 1}: <image>\n" for i in range(len(num_patches_list))])
            question = prefix + text

        template = self.get_conv_template(self.model.template)
        template.system_message = self.model.system_message
        template.append_message(template.roles[0], question)
        template.append_message(template.roles[1], None)
        query = template.get_prompt()

        for n_patch in num_patches_list:
            image_tokens = (
                self.IMG_START_TOKEN
                + (self.IMG_CONTEXT_TOKEN * self.model.num_image_token * n_patch)
                + self.IMG_END_TOKEN
            )
            query = query.replace("<image>", image_tokens, 1)
        return query

    def _encode_internvl3_inputs(
        self, internvl3_inputs: list[dict[str, torch.Tensor | list[int] | str]]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not internvl3_inputs:
            raise ValueError("internvl3_inputs is empty.")

        device = next(self.model.parameters()).device
        dtype = next(self.model.parameters()).dtype

        queries: list[str] = []
        pixel_values_list: list[torch.Tensor] = []
        image_flags_list: list[torch.Tensor] = []
        for item in internvl3_inputs:
            text = item.get("language", "Perform the task.")
            num_patches_list = item.get("num_patches_list", [])
            queries.append(self._build_query(text, num_patches_list))

            pixel_values = item.get("pixel_values")
            if pixel_values is not None:
                pixel_values_list.append(pixel_values)
                image_flags_list.append(
                    torch.ones((pixel_values.shape[0], 1), dtype=torch.long)
                )

        if not pixel_values_list:
            raise ValueError("InternVL3 inputs require pixel_values.")

        model_inputs = self.tokenizer(queries, return_tensors="pt", padding=True)
        input_ids = model_inputs["input_ids"].to(device)
        attention_mask = model_inputs["attention_mask"].to(device)
        self._set_tr_context(input_ids, attention_mask)

        pixel_values = torch.cat(pixel_values_list, dim=0).to(device=device, dtype=dtype, non_blocking=True)
        image_flags = torch.cat(image_flags_list, dim=0).to(device=device, dtype=torch.long, non_blocking=True)

        return self._forward_language_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            pixel_values=pixel_values,
            image_flags=image_flags,
        )

    def forward(self, vl_input: BatchFeature) -> BatchFeature:
        self.set_frozen_modules_to_eval_mode()

        internvl3_inputs = dict(vl_input)
        if "internvl3_inputs" in internvl3_inputs:
            hidden, mask = self._encode_internvl3_inputs(internvl3_inputs["internvl3_inputs"])
        else:
            if "input_ids" in internvl3_inputs:
                self._set_tr_context(
                    internvl3_inputs["input_ids"],
                    internvl3_inputs.get("attention_mask"),
                )
            hidden, mask = self._forward_language_model(
                input_ids=internvl3_inputs["input_ids"],
                attention_mask=internvl3_inputs.get("attention_mask"),
                pixel_values=internvl3_inputs.get("pixel_values"),
                image_flags=internvl3_inputs.get("image_flags"),
                position_ids=internvl3_inputs.get("position_ids"),
            )

        features = self.project(hidden)
        tr_info = self.tr_layer.last_losses if self.tr_layer is not None else None
        return BatchFeature(
            data={
                "backbone_features": features,
                "backbone_attention_mask": mask,
                "tr_info": tr_info,
            }
        )


BACKBONE_FEATURE_KEY = "backbone_features"
ACTION_KEY = "action_pred"
LOSS_KEY = "loss"
ERROR_MSG = "Error: unexpected input/output"
N_COLOR_CHANNELS = 3


# config
@dataclass
class ModeVLAV1Config(PretrainedConfig):
    model_type = "modevla_v1"
    backbone_cfg: dict = field(default_factory=dict, metadata={"help": "Backbone configuration."})
    action_head_cfg: dict = field(default_factory=dict, metadata={"help": "Action head configuration."})
    action_horizon: int = field(default=16, metadata={"help": "Action horizon."})
    action_dim: int = field(default=32, metadata={"help": "Action dimension."})
    compute_dtype: str = field(default="float32", metadata={"help": "Compute dtype."})

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # Ensure required fields exist even if absent in the loaded HF config
        self.backbone_cfg = kwargs.get("backbone_cfg", {}) or {}
        self.action_head_cfg = kwargs.get("action_head_cfg", {}) or {}
        self.action_horizon = kwargs.get("action_horizon", 16)
        self.action_dim = kwargs.get("action_dim", 32)
        self.compute_dtype = kwargs.get("compute_dtype", "float32")


# real model
class ModeVLAV1(PreTrainedModel):
    supports_gradient_checkpointing = True
    config_class = ModeVLAV1Config
    """
    we expect the backbone output to have a key 'backbone_features' with shape (batch_size, n, hidden_size)
    here n is variable and can be e.g. time, 1 or user specified
    we expect the action head output to have a key 'action_pred' with shape (batch_size, time, action_dim) during inference time
    we expect these to have type BatchFeature, and they can of course have many other user specified keys too
    """

    def __init__(
        self,
        config: ModeVLAV1Config,
        local_model_path: str,
    ):
        super().__init__(config)
        self.local_model_path = local_model_path

        # Guard against missing cfg blocks when loading a freshly converted checkpoint
        preset_scale = getattr(config, "scale", "medium")
        preset = SCALE_PRESETS.get(preset_scale, SCALE_PRESETS["medium"])

        if not isinstance(config.backbone_cfg, dict) or not config.backbone_cfg:
            config.backbone_cfg = {
                "model_path": local_model_path,
                "tokenizer_assets_repo": DEFAULT_TOKENIZER_ASSETS_REPO,
                "tune_llm": False,
                "tune_visual": False,
                "project_to_dim": preset["project_to_dim"],
                "lora_rank": 0,
                "lora_alpha": 16,
                "lora_dropout": 0.1,
                "lora_full_model": False,
                "tr_cfg": None,
            }
        if not isinstance(config.action_head_cfg, dict) or not config.action_head_cfg:
            # Minimal defaults; adjust if your action space differs
            config.action_head_cfg = {
                "action_dim": getattr(config, "action_dim", 32),
                "action_horizon": getattr(config, "action_horizon", 16),
                "max_state_dim": getattr(config, "max_state_dim", 64),
                "max_action_dim": getattr(config, "action_dim", 32),
                "max_num_embodiments": 32,
                "input_embedding_dim": preset["input_embedding_dim"],
                "backbone_embedding_dim": preset["backbone_embedding_dim"],
                "vl_projection_hidden_dim": preset["vl_projection_hidden_dim"],
                "hidden_size": preset["hidden_size"],
                "vl_self_attention_cfg": preset["vl_self_attention_cfg"],
                "diffusion_model_cfg": preset["diffusion_model_cfg"],
            }

        self.backbone = InternVL3Backbone(**config.backbone_cfg)
        action_head_cfg = FlowmatchingActionHeadConfig(**config.action_head_cfg)
        self.action_head = FlowmatchingActionHead(action_head_cfg)

        self.action_horizon = config.action_horizon
        self.action_dim = config.action_dim
        self.compute_dtype = config.compute_dtype
        self._tr_step = 0
        self._tr_schedule_cache = {}

    def validate_inputs(self, inputs):
        # NOTE -- this should be handled internally by the model
        # however, doing that will likely be breaking changes -- so we'll need to do it after the deadline

        detected_error = False
        error_msg = ERROR_MSG
        if "action" in inputs:
            action = inputs["action"]
            # In inference, action may be omitted or None; validate only when it's a tensor.
            if action is None:
                pass  # allow None during inference
            elif isinstance(action, torch.Tensor):
                shape_ok = (
                    len(action.shape) == 3
                    and action.shape[1] == self.action_horizon
                    and action.shape[2] == self.action_dim
                )
                if not shape_ok:
                    error_msg += f"\n{action.shape=}"
                    detected_error = True
            else:
                # Unexpected non-tensor type provided for action
                error_msg += f"\nInvalid type for action: {type(action)}"
                detected_error = True

        if "video" in inputs:
            video = inputs["video"]
            type_ok = isinstance(video, np.ndarray)
            dtype_ok = video.dtype == np.uint8
            shape_ok = len(video.shape) == 6 and video.shape[3] == N_COLOR_CHANNELS
            if not type_ok:
                error_msg += f"\n{type(video)=}"
                detected_error = True
            if not dtype_ok:
                error_msg += f"\n{video.dtype=}"
                detected_error = True
            if not shape_ok:
                error_msg += f"\n{video.shape=}"
                detected_error = True

        if detected_error:
            raise ValueError(error_msg)

    def validate_data(self, action_head_outputs, backbone_outputs, is_training):
        fail_backbone = (
            not isinstance(backbone_outputs, BatchFeature) or BACKBONE_FEATURE_KEY not in backbone_outputs
        )

        if fail_backbone:
            error_msg = ERROR_MSG
            error_msg += f"\n{isinstance(backbone_outputs, BatchFeature)=}"
            error_msg += f"\n{BACKBONE_FEATURE_KEY in backbone_outputs=}"
            error_msg += f"\n{backbone_outputs[BACKBONE_FEATURE_KEY].shape=}"
            raise ValueError(error_msg)

        fail_action_head = (not isinstance(action_head_outputs, BatchFeature)) or not (
            (
                LOSS_KEY in action_head_outputs and is_training
            )  # there might not be an action prediction during training
            or (
                ACTION_KEY in action_head_outputs
                and action_head_outputs[ACTION_KEY].shape[1] == self.action_horizon
                and action_head_outputs[ACTION_KEY].shape[2] == self.action_dim
            )
        )

        if fail_action_head:
            error_msg = ERROR_MSG
            error_msg += f"\n{isinstance(action_head_outputs, BatchFeature)=}"
            error_msg += f"\n{LOSS_KEY in action_head_outputs=}"
            error_msg += f"\n{action_head_outputs[ACTION_KEY].shape=}"
            error_msg += f"\n{self.action_horizon=}"
            error_msg += f"\n{self.action_dim=}"
            raise ValueError(error_msg)

    def _schedule_scale(self, step: int, schedule_steps: int, schedule_type: str) -> float:
        if schedule_steps <= 0:
            return 1.0
        progress = min(step, schedule_steps) / float(schedule_steps)
        if schedule_type == "cosine":
            return 0.5 * (1.0 - math.cos(math.pi * progress))
        if schedule_type == "linear":
            return progress
        return 1.0

    def _parse_step_schedule(self, schedule: str | None) -> list[tuple[int, float]] | None:
        if not schedule:
            return None
        schedule = schedule.strip()
        if not schedule:
            return None
        cached = self._tr_schedule_cache.get(schedule)
        if cached is not None:
            return cached
        items: list[tuple[int, float]] = []
        for part in schedule.split(","):
            part = part.strip()
            if not part:
                continue
            if ":" not in part:
                logging.warning("[MODEVLA] Invalid schedule entry (missing ':'): %s", part)
                continue
            step_str, value_str = part.split(":", 1)
            try:
                step = int(step_str.strip())
                value = float(value_str.strip())
            except ValueError:
                logging.warning("[MODEVLA] Invalid schedule entry: %s", part)
                continue
            items.append((step, value))
        if not items:
            return None
        items.sort(key=lambda item: item[0])
        self._tr_schedule_cache[schedule] = items
        return items

    def _step_schedule_value(self, step: int, schedule: str | None) -> float:
        items = self._parse_step_schedule(schedule)
        if not items:
            return 1.0
        value = items[0][1]
        for sched_step, sched_value in items:
            if step >= sched_step:
                value = sched_value
            else:
                break
        return value

    def forward(
        self,
        inputs: dict,
    ) -> BatchFeature:
        backbone_inputs, action_inputs = self.prepare_input(inputs)
        backbone_outputs = self.backbone(backbone_inputs)
        action_head_outputs = self.action_head(backbone_outputs, action_inputs)
        tr_info = backbone_outputs.get("tr_info") if isinstance(backbone_outputs, BatchFeature) else None
        if tr_info:
            if self.training:
                self._tr_step += 1
            task_loss = action_head_outputs.get("loss")
            total_loss = task_loss
            tr_cfg = getattr(self.backbone, "tr_cfg", {}) if hasattr(self, "backbone") else {}
            router_frozen = bool(tr_cfg.get("freeze_router", False))
            schedule_type = tr_cfg.get("schedule_type", "linear")
            z_schedule = tr_cfg.get("z_schedule")
            z_scale = self._step_schedule_value(self._tr_step, z_schedule)
            if z_scale == 1.0 and not z_schedule:
                z_scale = self._schedule_scale(
                    self._tr_step,
                    int(tr_cfg.get("z_schedule_steps", 0)),
                    schedule_type,
                )
            cost_schedule = tr_cfg.get("cost_schedule")
            cost_scale = self._step_schedule_value(self._tr_step, cost_schedule)
            if cost_scale == 1.0 and not cost_schedule:
                cost_scale = self._schedule_scale(
                    self._tr_step,
                    int(tr_cfg.get("cost_schedule_steps", 0)),
                    schedule_type,
                )

            if (not router_frozen) and tr_cfg.get("z_loss", False) and tr_info.get("router_z_loss") is not None:
                z_coeff = float(tr_cfg.get("z_coeff", 1e-3))
                total_loss = total_loss + z_coeff * z_scale * tr_info["router_z_loss"]

            if (not router_frozen) and tr_cfg.get("cost_coeff", 0.0) > 0.0 and tr_info.get("cost_loss") is not None:
                cost_coeff = float(tr_cfg.get("cost_coeff", 0.0))
                total_loss = total_loss + cost_coeff * cost_scale * tr_info["cost_loss"]

            action_head_outputs["task_loss"] = task_loss
            action_head_outputs["loss"] = total_loss
            action_head_outputs["tr_router_z_loss"] = tr_info.get("router_z_loss")
            action_head_outputs["tr_cost_loss"] = tr_info.get("cost_loss")
            route_vis = tr_info.get("route_counts_vis")
            if route_vis is not None:
                if torch.is_tensor(route_vis):
                    route_vis = route_vis.detach().cpu().tolist()
                action_head_outputs["tr_route_vis_counts"] = route_vis
            route_txt = tr_info.get("route_counts_txt")
            if route_txt is not None:
                if torch.is_tensor(route_txt):
                    route_txt = route_txt.detach().cpu().tolist()
                action_head_outputs["tr_route_txt_counts"] = route_txt

        self.validate_data(action_head_outputs, backbone_outputs, is_training=True)
        return action_head_outputs

    def get_action(
        self,
        inputs: dict,
    ) -> BatchFeature:
        backbone_inputs, action_inputs = self.prepare_input(inputs)
        # Because the behavior of backbones remains the same for training and inference, we can use `forward` for backbones.
        backbone_outputs = self.backbone(backbone_inputs)
        action_head_outputs = self.action_head.get_action(backbone_outputs, action_inputs)
        self.validate_data(action_head_outputs, backbone_outputs, is_training=False)
        return action_head_outputs

    def prepare_input(self, inputs) -> tuple[BatchFeature, BatchFeature]:
        self.validate_inputs(inputs)
        backbone_inputs = self.backbone.prepare_input(inputs)
        action_inputs = self.action_head.prepare_input(inputs)

        def to_device_with_maybe_dtype(x):
            # Cast floating tensors to a memory-efficient compute dtype when requested.
            # Rationale: Upcasting backbone activations to fp32 significantly increases VRAM.
            # When compute_dtype is bfloat16, prefer bf16 for activations to match AMP behavior.
            if not isinstance(x, torch.Tensor):
                return x
            if torch.is_floating_point(x):
                if getattr(self, "compute_dtype", None) == "bfloat16":
                    return x.to(self.device, dtype=torch.bfloat16)
                # Fallback: preserve previous behavior if not using bf16 compute
                return x.to(self.device, dtype=self.action_head.dtype)
            # Non-floating tensors: move device only
            return x.to(self.device)

        backbone_inputs = tree.map_structure(to_device_with_maybe_dtype, backbone_inputs)
        action_inputs = tree.map_structure(to_device_with_maybe_dtype, action_inputs)
        return backbone_inputs, action_inputs

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path: str, **kwargs):
        tune_visual = kwargs.pop("tune_visual", False)
        tune_llm = kwargs.pop("tune_llm", False)
        tune_projector = kwargs.pop("tune_projector", True)
        tune_diffusion_model = kwargs.pop("tune_diffusion_model", True)
        diffusion_unfreeze_layers = kwargs.pop("diffusion_unfreeze_layers", None)
        use_bf16 = kwargs.get("use_bf16", True)  # Default to bf16.
        lora_rank = kwargs.pop("lora_rank", 0)
        lora_alpha = kwargs.pop("lora_alpha", 16)
        lora_dropout = kwargs.pop("lora_dropout", 0.1)
        lora_full_model = kwargs.pop("lora_full_model", False)
        scale = kwargs.pop("scale", "medium").lower()
        tokenizer_assets_repo = kwargs.pop("tokenizer_assets_repo", DEFAULT_TOKENIZER_ASSETS_REPO)
        tr_cfg = kwargs.pop("tr_cfg", None)
        if tr_cfg is None:
            tr_cfg = kwargs.pop("mor_cfg", None)

        logging.info(
            "Loading pretrained dual brain from %s (Manual Mode)",
            pretrained_model_name_or_path,
        )

        try:
            local_model_path = snapshot_download(pretrained_model_name_or_path, repo_type="model")
        except (HFValidationError, RepositoryNotFoundError):
            local_model_path = pretrained_model_name_or_path

        preset = SCALE_PRESETS.get(scale)
        if preset is None:
            raise ValueError(f"Unknown scale '{scale}'. Expected one of {list(SCALE_PRESETS)}")

        config = cls.config_class()
        config.scale = scale
        config.backbone_cfg = {
            "model_path": local_model_path,
            "tokenizer_assets_repo": tokenizer_assets_repo,
            "tune_llm": tune_llm,
            "tune_visual": tune_visual,
            "project_to_dim": preset["project_to_dim"],
            "load_bf16": use_bf16,
            "lora_rank": lora_rank,
            "lora_alpha": lora_alpha,
            "lora_dropout": lora_dropout,
            "lora_full_model": lora_full_model,
            "tr_cfg": tr_cfg,
        }

        if not config.action_head_cfg:
            config.action_head_cfg = {
                "action_dim": getattr(config, "action_dim", 32),
                "action_horizon": getattr(config, "action_horizon", 16),
                "max_state_dim": getattr(config, "max_state_dim", 64),
                "max_action_dim": getattr(config, "action_dim", 32),
                "max_num_embodiments": 32,
                "input_embedding_dim": preset["input_embedding_dim"],
                "backbone_embedding_dim": preset["backbone_embedding_dim"],
                "vl_projection_hidden_dim": preset["vl_projection_hidden_dim"],
                "hidden_size": preset["hidden_size"],
                "vl_self_attention_cfg": preset["vl_self_attention_cfg"],
                "diffusion_model_cfg": preset["diffusion_model_cfg"],
            }
        if diffusion_unfreeze_layers is not None:
            config.action_head_cfg["diffusion_unfreeze_layers"] = diffusion_unfreeze_layers

        model = cls(config, local_model_path=local_model_path)

        model.backbone.set_trainable_parameters(tune_visual=tune_visual, tune_llm=tune_llm)
        action_head_unfreeze = config.action_head_cfg.get("diffusion_unfreeze_layers", 0)
        model.action_head.set_trainable_parameters(
            tune_projector=tune_projector,
            tune_diffusion_model=tune_diffusion_model,
            diffusion_unfreeze_layers=action_head_unfreeze,
        )

        return model
