from __future__ import annotations

import logging
import weakref
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.modeling_flash_attention_utils import FlashAttentionKwargs
from transformers.processing_utils import Unpack

from lerobot.policies.modevla.tr.util import ROUTER_TYPES
from .tr_losses import cost_loss, z_loss


class TRContext:
    def __init__(self):
        self.vision_mask: Optional[torch.Tensor] = None
        self.text_mask: Optional[torch.Tensor] = None


class TRTokenRouter(nn.Module):
    """Token router that selects which block group processes each token."""

    def __init__(
        self,
        config,
        block_list,
        tr_cfg: dict,
        tr_context: TRContext,
        llm_model: Optional[nn.Module] = None,
    ):
        super().__init__()
        self.tr = True
        self.tr_type = "token"
        self.config = config
        self.block_list = block_list
        self.tr_cfg = tr_cfg
        self.tr_context = tr_context
        self._llm_model_ref = weakref.ref(llm_model) if llm_model is not None else None

        self.training_step = 0
        self.num_routes = int(tr_cfg.get("num_routes", len(block_list)))
        if len(block_list) != self.num_routes:
            raise ValueError("block_list length must match num_routes")
        self.attention_type = "full_attention"

        router_type = tr_cfg.get("router_type", "linear")
        self.router = ROUTER_TYPES[router_type](config, out_dim=self.num_routes)

        self.bal_warmup_step = int(tr_cfg.get("bal_warmup_step", 0))

        balancing = str(tr_cfg.get("balancing", "loss_free"))
        if balancing != "loss_free":
            raise ValueError("TRTokenRouter only supports balancing='loss_free'.")

        gating = str(tr_cfg.get("gating", "weighted"))
        if gating != "weighted":
            raise ValueError("TRTokenRouter only supports gating='weighted'.")
        self.gating = "weighted"

        routing_mode = str(tr_cfg.get("routing_mode", "varlen_flash"))
        if routing_mode != "varlen_flash":
            raise ValueError("TRTokenRouter only supports routing_mode='varlen_flash'.")
        self.routing_mode = "varlen_flash"

        self.register_parameter(
            "router_bias_vis",
            torch.nn.Parameter(torch.zeros(self.num_routes), requires_grad=False),
        )
        self.register_parameter(
            "router_bias_txt",
            torch.nn.Parameter(torch.zeros(self.num_routes), requires_grad=False),
        )
        self.register_buffer(
            "q_vis_buf",
            torch.tensor(tr_cfg.get("q_vis", [1 / self.num_routes] * self.num_routes), dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "q_txt_buf",
            torch.tensor(tr_cfg.get("q_txt", [1 / self.num_routes] * self.num_routes), dtype=torch.float32),
            persistent=False,
        )

        self.last_losses = {}

    def _get_proxy_block(self) -> Optional[nn.Module]:
        modules = object.__getattribute__(self, "_modules")
        block_list = modules.get("block_list")
        if isinstance(block_list, nn.ModuleList) and len(block_list) > 0:
            first_group = block_list[0]
            if isinstance(first_group, nn.ModuleList) and len(first_group) > 0:
                return first_group[0]
            if isinstance(first_group, nn.Module):
                return first_group
        return None

    def _get_llm_model(self) -> Optional[nn.Module]:
        if self._llm_model_ref is None:
            return None
        return self._llm_model_ref()

    def __getattr__(self, name: str):
        try:
            return super().__getattr__(name)
        except AttributeError:
            proxy = self._get_proxy_block()
            if proxy is not None and hasattr(proxy, name):
                return getattr(proxy, name)
            raise

    def reset_parameters(self):
        for block in self.block_list:
            for blk in block:
                blk.reset_parameters()

    def _masked_mean_probs(self, probs: torch.Tensor, mask: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
        if mask is None:
            return None
        mask = mask.to(dtype=probs.dtype)
        count = mask.sum()
        if count == 0:
            return torch.zeros(probs.shape[-1], device=probs.device, dtype=probs.dtype)
        masked = probs * mask.unsqueeze(-1)
        return masked.sum(dim=(0, 1)) / count

    def _route_counts(
        self,
        routes: torch.Tensor,
        mask: Optional[torch.Tensor],
    ) -> Optional[torch.Tensor]:
        if mask is None:
            return None
        if mask.numel() == 0:
            return torch.zeros(self.num_routes, device=routes.device, dtype=torch.long)
        mask = mask.to(dtype=torch.bool)
        selected = routes[mask]
        if selected.numel() == 0:
            return torch.zeros(self.num_routes, device=routes.device, dtype=torch.long)
        return torch.bincount(selected, minlength=self.num_routes)

    def _coerce_attention_mask_2d(self, attention_mask: torch.Tensor) -> torch.Tensor:
        if attention_mask.dim() == 2:
            return attention_mask
        if attention_mask.dim() == 4:
            mask = attention_mask[:, 0, 0, :]
            if mask.dtype.is_floating_point:
                valid = mask > (torch.finfo(mask.dtype).min / 2)
                return valid.to(dtype=attention_mask.dtype)
            return mask
        raise NotImplementedError("Attention mask has unexpected dimensions")

    def _build_position_embeddings(
        self,
        layer: nn.Module,
        hidden_states: torch.Tensor,
        position_ids: Optional[torch.LongTensor],
        *,
        rotary_emb: Optional[nn.Module] = None,
    ) -> Optional[tuple[torch.Tensor, torch.Tensor]]:
        if position_ids is None:
            return None
        if position_ids.dim() == 1:
            position_ids = position_ids.unsqueeze(0)
        if position_ids.dim() != 2:
            return None

        attn = getattr(layer, "self_attn", None) or getattr(layer, "self_attention", None)
        if rotary_emb is None:
            if attn is not None:
                rotary_emb = getattr(attn, "rotary_emb", None)
            llm_model = self._get_llm_model()
            if rotary_emb is None and llm_model is not None:
                rotary_emb = getattr(llm_model, "rotary_emb", None)
        if rotary_emb is None:
            return None

        batch_size, seq_len = position_ids.shape

        num_heads = getattr(attn, "num_heads", None) if attn is not None else None
        if num_heads is None and attn is not None:
            num_heads = getattr(attn, "num_attention_heads", None)
        if num_heads is None:
            num_heads = getattr(self.config, "num_attention_heads", None)
        if num_heads is None:
            num_heads = getattr(self.config, "num_heads", None)

        head_dim = getattr(attn, "head_dim", None) if attn is not None else None
        if head_dim is None and attn is not None:
            q_proj = getattr(attn, "q_proj", None)
            if q_proj is not None and hasattr(q_proj, "weight") and num_heads:
                head_dim = int(q_proj.weight.shape[0]) // int(num_heads)

        hidden_size = getattr(self.config, "hidden_size", None)
        if head_dim is None and hidden_size is not None and num_heads:
            head_dim = hidden_size // num_heads

        if head_dim is None:
            cfg_head_dim = getattr(self.config, "head_dim", None)
            if cfg_head_dim is not None:
                if hidden_size is not None and num_heads:
                    inferred = hidden_size // num_heads
                    if inferred == cfg_head_dim:
                        head_dim = cfg_head_dim
                else:
                    head_dim = cfg_head_dim

        seq_len_for_align = (
            int(hidden_states.shape[1]) if hidden_states.dim() == 3 else int(hidden_states.shape[0])
        )

        def _align_rotary_emb(cos: torch.Tensor, sin: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            if head_dim is None:
                return cos, sin
            if cos.dim() == 2:
                if cos.size(0) == head_dim and cos.size(1) == seq_len_for_align:
                    cos = cos.transpose(0, 1)
                    sin = sin.transpose(0, 1)
                return cos, sin
            if cos.dim() >= 3:
                if cos.size(-1) == seq_len_for_align and cos.size(-2) == head_dim:
                    cos = cos.transpose(-1, -2)
                    sin = sin.transpose(-1, -2)
            return cos, sin

        if num_heads is not None and head_dim is not None:
            dummy = hidden_states.new_zeros((batch_size, 1, seq_len, int(head_dim)))
            try:
                cos_raw, sin_raw = rotary_emb(dummy, position_ids)
                cos_aligned, sin_aligned = _align_rotary_emb(cos_raw, sin_raw)
                return cos_aligned, sin_aligned
            except TypeError:
                logging.debug(
                    "TRTokenRouter: rotary_emb(dummy, position_ids) signature mismatch; trying fallback."
                )

        try:
            cos_raw, sin_raw = rotary_emb(hidden_states, position_ids)
            cos_aligned, sin_aligned = _align_rotary_emb(cos_raw, sin_raw)
            return cos_aligned, sin_aligned
        except TypeError:
            seq_len = int(position_ids.max().item()) + 1 if position_ids.numel() > 0 else hidden_states.shape[1]
            try:
                cos_raw, sin_raw = rotary_emb(seq_len, device=hidden_states.device)
                cos_aligned, sin_aligned = _align_rotary_emb(cos_raw, sin_raw)
                return cos_aligned, sin_aligned
            except TypeError:
                try:
                    cos_raw, sin_raw = rotary_emb(seq_len, hidden_states.device)
                    cos_aligned, sin_aligned = _align_rotary_emb(cos_raw, sin_raw)
                    return cos_aligned, sin_aligned
                except (TypeError, RuntimeError, ValueError, AttributeError) as exc:
                    logging.debug("TRTokenRouter: rotary embedding fallback failed: %s", exc)
                    return None

    def _get_flash_attn_ops(self):
        try:
            from flash_attn import flash_attn_varlen_func  # type: ignore
            from flash_attn.bert_padding import pad_input, unpad_input  # type: ignore
        except (ImportError, OSError) as exc:
            logging.debug("TRTokenRouter: flash-attn ops unavailable: %s", exc)
            return None, None, None
        return flash_attn_varlen_func, unpad_input, pad_input

    def _get_rotary_emb(self, layer: nn.Module) -> Optional[nn.Module]:
        attn = getattr(layer, "self_attn", None) or getattr(layer, "self_attention", None)
        rotary_emb = getattr(attn, "rotary_emb", None) if attn is not None else None
        if rotary_emb is None:
            llm_model = self._get_llm_model()
            if llm_model is not None:
                rotary_emb = getattr(llm_model, "rotary_emb", None)
        return rotary_emb

    def _flatten_rotary_emb(
        self,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if cos.dim() == 4 and cos.size(0) == 1:
            cos = cos.squeeze(0)
            sin = sin.squeeze(0)
        if cos.dim() == 3:
            if cos.size(0) == 1:
                cos = cos.squeeze(0)
                sin = sin.squeeze(0)
            elif cos.size(1) == 1:
                cos = cos.squeeze(1)
                sin = sin.squeeze(1)
        if cos.dim() != 2:
            raise RuntimeError("TRTokenRouter: unexpected rotary_emb shape")
        return cos, sin

    def _rotate_half(self, x: torch.Tensor) -> torch.Tensor:
        split = x.shape[-1] // 2
        x1 = x[..., :split]
        x2 = x[..., split:]
        return torch.cat((-x2, x1), dim=-1)

    def _apply_rotary_pos_emb(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        cos = cos.to(dtype=q.dtype, device=q.device).unsqueeze(1)
        sin = sin.to(dtype=q.dtype, device=q.device).unsqueeze(1)
        q = (q * cos) + (self._rotate_half(q) * sin)
        k = (k * cos) + (self._rotate_half(k) * sin)
        return q, k

    def _flash_attention_varlen(
        self,
        layer: nn.Module,
        attn: nn.Module,
        hidden_states: torch.Tensor,
        position_ids: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
        flash_attn_varlen_func,
        pos_emb: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> torch.Tensor:
        num_heads = getattr(attn, "num_heads", None)
        if num_heads is None:
            num_heads = getattr(attn, "num_attention_heads", None)
        if num_heads is None:
            num_heads = getattr(self.config, "num_attention_heads", None)
        num_kv_heads = getattr(attn, "num_key_value_heads", None)
        if num_kv_heads is None:
            num_kv_heads = getattr(attn, "num_kv_heads", None)

        head_dim = getattr(attn, "head_dim", None)
        if head_dim is None:
            cfg_head_dim = getattr(self.config, "head_dim", None)
            if cfg_head_dim is not None:
                head_dim = int(cfg_head_dim)

        q_proj = attn.q_proj
        k_proj = attn.k_proj
        v_proj = attn.v_proj
        q = q_proj(hidden_states)
        k = k_proj(hidden_states)
        v = v_proj(hidden_states)

        q_proj_out = q.shape[-1]
        k_proj_out = k.shape[-1]

        if head_dim is None:
            if num_heads is not None and q_proj_out % int(num_heads) == 0:
                head_dim = q_proj_out // int(num_heads)
            elif num_kv_heads is not None and k_proj_out % int(num_kv_heads) == 0:
                head_dim = k_proj_out // int(num_kv_heads)

        if head_dim is None:
            raise RuntimeError("TRTokenRouter: unable to infer attention head_dim.")

        head_dim = int(head_dim)

        if num_heads is None or q_proj_out != int(num_heads) * head_dim:
            if q_proj_out % head_dim != 0:
                raise RuntimeError("TRTokenRouter: q_proj output is not divisible by head_dim.")
            num_heads = q_proj_out // head_dim
        if num_kv_heads is None or k_proj_out != int(num_kv_heads) * head_dim:
            if k_proj_out % head_dim != 0:
                raise RuntimeError("TRTokenRouter: k_proj output is not divisible by head_dim.")
            num_kv_heads = k_proj_out // head_dim

        q = q.reshape(-1, int(num_heads), int(head_dim))
        k = k.reshape(-1, int(num_kv_heads), int(head_dim))
        v = v.reshape(-1, int(num_kv_heads), int(head_dim))

        if pos_emb is None:
            pos_ids = position_ids
            if pos_ids.dim() == 1:
                pos_ids = pos_ids.unsqueeze(0)
            pos_emb = self._build_position_embeddings(layer, hidden_states.unsqueeze(0), pos_ids)
        if pos_emb is None:
            raise RuntimeError("TRTokenRouter: rotary_emb is required for varlen flash attention.")
        cos, sin = self._flatten_rotary_emb(*pos_emb)
        q, k = self._apply_rotary_pos_emb(q, k, cos, sin)

        dropout_p = getattr(attn, "attention_dropout", None)
        if dropout_p is None:
            dropout_p = getattr(attn, "attn_dropout", None)
        if dropout_p is None:
            dropout_p = getattr(attn, "dropout", 0.0)
        dropout_p = float(dropout_p)
        if not self.training:
            dropout_p = 0.0

        softmax_scale = getattr(attn, "softmax_scale", None)
        if softmax_scale is None:
            softmax_scale = getattr(attn, "scaling", None)
        if softmax_scale is None:
            softmax_scale = 1.0 / (int(head_dim) ** 0.5)

        attn_output = flash_attn_varlen_func(
            q,
            k,
            v,
            cu_seqlens,
            cu_seqlens,
            max_seqlen,
            max_seqlen,
            dropout_p=dropout_p,
            softmax_scale=softmax_scale,
            causal=True,
        )
        attn_output = attn_output.reshape(-1, int(num_heads) * int(head_dim))
        if attn_output.dtype != attn.o_proj.weight.dtype:
            attn_output = attn_output.to(attn.o_proj.weight.dtype)
        attn_output = attn.o_proj(attn_output)
        return attn_output

    def _forward_layer_varlen_flash(
        self,
        layer: nn.Module,
        hidden_states: torch.Tensor,
        position_ids: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
        flash_attn_varlen_func,
        pos_emb: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> torch.Tensor:
        residual = hidden_states
        input_layernorm = getattr(layer, "input_layernorm", None)
        if input_layernorm is not None:
            hidden_states = input_layernorm(hidden_states)
            if isinstance(hidden_states, (tuple, list)):
                hidden_states = hidden_states[0]

        attn = getattr(layer, "self_attn", None)
        if attn is None:
            raise RuntimeError("TRTokenRouter: varlen flash requires self_attn in the block.")

        attn_output = self._flash_attention_varlen(
            layer,
            attn,
            hidden_states,
            position_ids,
            cu_seqlens,
            max_seqlen,
            flash_attn_varlen_func,
            pos_emb=pos_emb,
        )
        if attn_output.dtype != residual.dtype:
            attn_output = attn_output.to(residual.dtype)
        hidden_states = residual + attn_output

        residual = hidden_states
        post_attention_layernorm = getattr(layer, "post_attention_layernorm", None)
        if post_attention_layernorm is not None:
            hidden_states = post_attention_layernorm(hidden_states)
            if isinstance(hidden_states, (tuple, list)):
                hidden_states = hidden_states[0]

        mlp = getattr(layer, "mlp", None)
        if mlp is None:
            return hidden_states
        mlp_input = hidden_states
        up_proj = getattr(mlp, "up_proj", None)
        if up_proj is not None and hasattr(up_proj, "weight"):
            target_dtype = up_proj.weight.dtype
            if mlp_input.dtype != target_dtype:
                mlp_input = mlp_input.to(target_dtype)
        mlp_output = mlp(mlp_input)
        if isinstance(mlp_output, (tuple, list)):
            mlp_output = mlp_output[0]
        if mlp_output.dtype != residual.dtype:
            mlp_output = mlp_output.to(residual.dtype)
        hidden_states = residual + mlp_output
        return hidden_states

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_value=None,
        output_attentions: Optional[bool] = False,
        use_cache: Optional[bool] = False,
        cache_position: Optional[torch.LongTensor] = None,
        **kwargs: Unpack[FlashAttentionKwargs],
    ):
        bs, seq_len, _ = x.shape
        is_training = self.training
        router_frozen = bool(self.tr_cfg.get("freeze_router", False))
        if is_training and not router_frozen:
            self.training_step += 1

        kwargs.pop("position_embeddings", None)
        kwargs.pop("cache_position", None)
        input_x = x
        work_x = x
        did_clone = False
        # Packed routing does not support KV cache semantics; force-disable to avoid RoPE mismatch.
        use_cache = False
        past_key_value = None
        cache_position = None

        if position_ids is None:
            position_ids = (
                torch.arange(seq_len, device=x.device, dtype=torch.long)
                .unsqueeze(0)
                .expand(bs, -1)
            )
        elif position_ids.dim() == 1:
            position_ids = position_ids.unsqueeze(0).expand(bs, -1)
        elif position_ids.dim() == 2:
            if position_ids.size(0) == 1 and bs > 1:
                position_ids = position_ids.expand(bs, -1)
            if position_ids.size(0) != bs or position_ids.size(1) != seq_len:
                position_ids = (
                    torch.arange(seq_len, device=x.device, dtype=torch.long)
                    .unsqueeze(0)
                    .expand(bs, -1)
                )
        else:
            position_ids = (
                torch.arange(seq_len, device=x.device, dtype=torch.long)
                .unsqueeze(0)
                .expand(bs, -1)
            )

        if attention_mask is None:
            attention_mask_2d = torch.ones((bs, seq_len), device=x.device, dtype=torch.long)
        else:
            attention_mask_2d = self._coerce_attention_mask_2d(attention_mask)

        if not x.is_cuda:
            raise RuntimeError("TRTokenRouter: varlen flash routing requires CUDA tensors.")
        flash_attn_varlen_func, unpad_input, _ = self._get_flash_attn_ops()
        if flash_attn_varlen_func is None:
            raise RuntimeError("TRTokenRouter: flash-attn is required for varlen flash routing.")

        temp = float(self.tr_cfg.get("temp", 1.0))
        alpha = float(self.tr_cfg.get("alpha", 1.0))
        vis_mask = self.tr_context.vision_mask
        txt_mask = self.tr_context.text_mask
        valid_mask = attention_mask_2d.to(dtype=torch.bool) if attention_mask_2d is not None else None
        use_router_unpad = valid_mask is not None and not valid_mask.all()

        if use_router_unpad:
            flat_valid = valid_mask.reshape(-1)
            valid_indices = torch.nonzero(flat_valid, as_tuple=False).squeeze(-1)
            if valid_indices.numel() == 0:
                router_weights = torch.zeros(
                    (bs, seq_len, self.num_routes),
                    device=x.device,
                    dtype=x.dtype,
                )
                router_probs = torch.zeros_like(router_weights)
                top_route_indices = torch.full(
                    (bs, seq_len),
                    -1,
                    device=x.device,
                    dtype=torch.long,
                )
                weights = torch.zeros((bs, seq_len), device=x.device, dtype=x.dtype)
            else:
                x_flat = x.reshape(-1, x.shape[-1])
                x_valid = x_flat.index_select(0, valid_indices).unsqueeze(0)
                router_weights_valid = self.router(x_valid / temp)
                if alpha != 1.0:
                    router_weights_valid = router_weights_valid * alpha

                bias_vis = self.router_bias_vis.view(1, 1, -1)
                bias_txt = self.router_bias_txt.view(1, 1, -1)
                if vis_mask is not None:
                    vis_valid = vis_mask.reshape(-1).index_select(0, valid_indices).unsqueeze(0)
                    router_weights_valid = router_weights_valid + torch.where(
                        vis_valid.unsqueeze(-1), bias_vis, bias_txt
                    )
                elif txt_mask is not None:
                    router_weights_valid = router_weights_valid + bias_txt

                router_probs_valid = F.softmax(router_weights_valid, dim=-1)

                if is_training and (not router_frozen) and self.training_step < self.bal_warmup_step:
                    top_route_indices_valid = (
                        torch.ones(
                            (1, router_probs_valid.shape[1]),
                            device=x.device,
                            dtype=torch.long,
                        )
                        * (self.num_routes - 1)
                    )
                    self.router_bias_vis *= 0.0
                    self.router_bias_txt *= 0.0
                else:
                    _, top_route_indices_valid = torch.topk(
                        router_probs_valid, 1, dim=-1, sorted=False
                    )

                if top_route_indices_valid.dim() == 2:
                    top_route_indices_valid = top_route_indices_valid.unsqueeze(-1)
                weights_valid = torch.gather(
                    router_probs_valid, dim=-1, index=top_route_indices_valid
                )
                weights_valid = weights_valid.squeeze(-1)
                top_route_indices_valid = top_route_indices_valid.squeeze(-1)

                router_probs = torch.zeros(
                    (bs * seq_len, self.num_routes),
                    device=x.device,
                    dtype=router_probs_valid.dtype,
                )
                router_weights = torch.zeros_like(router_probs)
                top_route_indices = torch.full(
                    (bs * seq_len,),
                    -1,
                    device=x.device,
                    dtype=torch.long,
                )
                weights = torch.zeros((bs * seq_len,), device=x.device, dtype=router_probs_valid.dtype)

                router_probs[valid_indices] = router_probs_valid.reshape(-1, self.num_routes)
                router_weights[valid_indices] = router_weights_valid.reshape(-1, self.num_routes)
                top_route_indices[valid_indices] = top_route_indices_valid.reshape(-1)
                weights[valid_indices] = weights_valid.reshape(-1)

                router_probs = router_probs.view(bs, seq_len, self.num_routes)
                router_weights = router_weights.view(bs, seq_len, self.num_routes)
                top_route_indices = top_route_indices.view(bs, seq_len)
                weights = weights.view(bs, seq_len)
        else:
            router_weights = self.router(x / temp)
            if alpha != 1.0:
                router_weights = router_weights * alpha

            bias_vis = self.router_bias_vis.view(1, 1, -1)
            bias_txt = self.router_bias_txt.view(1, 1, -1)
            if vis_mask is not None:
                router_weights = router_weights + torch.where(
                    vis_mask.unsqueeze(-1), bias_vis, bias_txt
                )
            elif txt_mask is not None:
                router_weights = router_weights + bias_txt

            router_probs = F.softmax(router_weights, dim=-1)

            if is_training and (not router_frozen) and self.training_step < self.bal_warmup_step:
                top_route_indices = (
                    torch.ones(bs, seq_len, device=x.device, dtype=torch.long)
                    * (self.num_routes - 1)
                )
                self.router_bias_vis *= 0.0
                self.router_bias_txt *= 0.0
            else:
                _, top_route_indices = torch.topk(router_probs, 1, dim=-1, sorted=False)
            if top_route_indices.dim() == 2:
                top_route_indices = top_route_indices.unsqueeze(-1)
            weights = torch.gather(router_probs, dim=-1, index=top_route_indices)
            weights = weights.squeeze(-1)
            top_route_indices = top_route_indices.squeeze(-1)

        raw_router_probs = router_probs

        route_counts_vis = None
        route_counts_txt = None
        if is_training and self.tr_cfg.get("print_route_counts", False):
            valid_mask = (
                attention_mask_2d.to(dtype=torch.bool)
                if attention_mask_2d is not None
                else torch.ones_like(top_route_indices, dtype=torch.bool)
            )
            if vis_mask is not None:
                route_counts_vis = self._route_counts(
                    top_route_indices,
                    vis_mask & valid_mask,
                )
            if txt_mask is not None:
                route_counts_txt = self._route_counts(
                    top_route_indices,
                    txt_mask & valid_mask,
                )

        last_outputs = None
        for index, block in enumerate(self.block_list):
            active_mask = top_route_indices >= index
            if attention_mask_2d is not None:
                active_mask = active_mask & attention_mask_2d.to(dtype=torch.bool)

            active_mask = active_mask.to(dtype=torch.bool)
            if not active_mask.any():
                continue
            # flash-attn == 2.8.6
            # unpad_out = unpad_input(work_x, active_mask)
            # x_unpad, unpad_indices, cu_seqlens, max_seqlen = unpad_out[:4]
            # flash-attn == 2.5.4
            x_unpad, unpad_indices, cu_seqlens, max_seqlen = unpad_input(work_x, active_mask)
            if unpad_indices.numel() == 0:
                continue
            pos_flat = position_ids.reshape(-1)
            pos_unpad = pos_flat.index_select(0, unpad_indices)
            routes_flat = top_route_indices.reshape(-1)
            routes_unpad = routes_flat.index_select(0, unpad_indices)
            weights_flat = weights.reshape(-1)
            weights_unpad = weights_flat.index_select(0, unpad_indices)

            pos_emb_cache: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
            for blk in block:
                rotary_emb = self._get_rotary_emb(blk)
                pos_emb = None
                if rotary_emb is not None:
                    cache_key = id(rotary_emb)
                    pos_emb = pos_emb_cache.get(cache_key)
                    if pos_emb is None:
                        pos_emb = self._build_position_embeddings(
                            blk,
                            x_unpad.unsqueeze(0),
                            pos_unpad,
                            rotary_emb=rotary_emb,
                        )
                        if pos_emb is None:
                            raise RuntimeError(
                                "TRTokenRouter: rotary_emb is required for varlen flash attention."
                            )
                        pos_emb_cache[cache_key] = pos_emb

                x_unpad = self._forward_layer_varlen_flash(
                    blk,
                    x_unpad,
                    pos_unpad,
                    cu_seqlens,
                    int(max_seqlen),
                    flash_attn_varlen_func,
                    pos_emb=pos_emb,
                )
            last_outputs = None

            finished_mask = routes_unpad == index
            if not did_clone:
                work_x = input_x.clone()
                did_clone = True
            update_src = x_unpad
            if finished_mask.any():
                if weights_unpad.dim() == 1:
                    weights_unpad = weights_unpad.unsqueeze(-1)
                gate = 1.0 + (weights_unpad - weights_unpad.detach())
                gate = gate.to(dtype=update_src.dtype)
                update_src = update_src.clone()
                update_src[finished_mask] = update_src[finished_mask] * gate[finished_mask]
            work_x_flat = work_x.view(-1, work_x.shape[-1])
            work_x_flat.index_copy_(
                0,
                unpad_indices,
                update_src.to(x.dtype),
            )

        balancing_ratio_vis = None
        balancing_ratio_txt = None
        router_z_loss = None
        cost_loss_val = None

        if is_training:
            balancing_ratio_vis = self._masked_mean_probs(router_probs, vis_mask)
            balancing_ratio_txt = self._masked_mean_probs(router_probs, txt_mask)

            if not router_frozen:
                q_vis = self.q_vis_buf.to(device=x.device, dtype=router_probs.dtype)
                q_txt = self.q_txt_buf.to(device=x.device, dtype=router_probs.dtype)
                u = float(self.tr_cfg.get("u", 0.01))
                with torch.no_grad():
                    if balancing_ratio_vis is not None:
                        self.router_bias_vis += u * torch.sign(q_vis - balancing_ratio_vis)
                    if balancing_ratio_txt is not None:
                        self.router_bias_txt += u * torch.sign(q_txt - balancing_ratio_txt)

            if (not router_frozen) and self.tr_cfg.get("z_loss", False):
                router_z_loss = z_loss(router_weights)

            if (not router_frozen) and self.tr_cfg.get("cost_coeff", 0.0) > 0.0:
                cost_k = torch.tensor(
                    self.tr_cfg.get("cost_k", list(range(self.num_routes))),
                    device=x.device,
                    dtype=router_probs.dtype,
                )
                cost_loss_val = cost_loss(router_probs, cost_k)

        if attention_mask_2d is not None and did_clone:
            work_x = torch.where(attention_mask_2d.to(torch.bool).unsqueeze(-1), work_x, input_x)

        self.last_losses = {
            "balancing_ratio_vis": balancing_ratio_vis,
            "balancing_ratio_txt": balancing_ratio_txt,
            "router_z_loss": router_z_loss,
            "cost_loss": cost_loss_val,
            "route_counts_vis": route_counts_vis,
            "route_counts_txt": route_counts_txt,
        }

        attention_weights = None
        if output_attentions and last_outputs is not None:
            if isinstance(last_outputs, (tuple, list)):
                attention_weights = last_outputs[1] if len(last_outputs) > 1 else None
            elif hasattr(last_outputs, "attentions"):
                attention_weights = last_outputs.attentions

        if output_attentions:
            return (work_x, attention_weights)
        return work_x

