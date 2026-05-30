from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn

from transformers.utils import ModelOutput


class LinearRouter(nn.Module):
    def __init__(self, config, out_dim=1):
        super().__init__()
        self.router = nn.Linear(config.hidden_size, out_dim, bias=False)
        self.router.weight.data.normal_(mean=0.0, std=config.initializer_range)

    def forward(self, x):
        return self.router(x)


class MLPRouter(nn.Module):
    def __init__(self, config, out_dim=1):
        super().__init__()
        self.router = nn.Sequential(
            nn.Linear(config.hidden_size, config.hidden_size * 2, bias=False),
            nn.GELU(),
            nn.Linear(config.hidden_size * 2, out_dim, bias=False),
        )
        for layer in self.router:
            if isinstance(layer, nn.Linear):
                layer.weight.data.normal_(mean=0.0, std=config.initializer_range)

    def forward(self, x):
        return self.router(x)


class WideMLPRouter(nn.Module):
    def __init__(self, config, out_dim=1):
        super().__init__()
        self.router = nn.Sequential(
            nn.Linear(config.hidden_size, config.hidden_size * 2, bias=False),
            nn.GELU(),
            nn.Linear(config.hidden_size * 2, out_dim, bias=False),
        )
        for layer in self.router:
            if isinstance(layer, nn.Linear):
                layer.weight.data.normal_(mean=0.0, std=config.initializer_range)

    def forward(self, x):
        return self.router(x)


ROUTER_TYPES = {
    "linear": LinearRouter,
    "mlp": MLPRouter,
    "wide_mlp": WideMLPRouter,
}


@dataclass
class TRLayerOutputWithPast(ModelOutput):
    hidden_state: Optional[torch.FloatTensor] = None
    attention_weights: Optional[torch.FloatTensor] = None
    balancing_ratio_vis: Optional[torch.FloatTensor] = None
    balancing_ratio_txt: Optional[torch.FloatTensor] = None
    router_z_loss: Optional[torch.FloatTensor] = None
    cost_loss: Optional[torch.FloatTensor] = None
