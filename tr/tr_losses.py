from __future__ import annotations

import torch


def cost_loss(p_soft: torch.Tensor, cost_k: torch.Tensor) -> torch.Tensor:
    if p_soft.dim() != 3:
        raise ValueError("p_soft must be (B, T, K)")
    expected = (p_soft * cost_k.view(1, 1, -1)).sum(dim=-1)
    return expected.mean()


def z_loss(logits: torch.Tensor) -> torch.Tensor:
    if logits.dim() != 3:
        raise ValueError("logits must be (B, T, K)")
    z = torch.logsumexp(logits, dim=-1)
    return (z ** 2).mean()
