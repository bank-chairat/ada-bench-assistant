"""DINOv2-small, written out by us so that only its numbers are used and no outside code (P-73). Numbers: Meta, Apache 2.0."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

WIDTH, HEADS, DEPTH, PATCH = 384, 6, 12, 14
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


class Block(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(WIDTH, eps=1e-6), nn.LayerNorm(WIDTH, eps=1e-6)
        self.q, self.k, self.v, self.o = (nn.Linear(WIDTH, WIDTH) for _ in range(4))
        self.f1, self.f2 = nn.Linear(WIDTH, 4 * WIDTH), nn.Linear(4 * WIDTH, WIDTH)
        self.s1, self.s2 = nn.Parameter(torch.ones(WIDTH)), nn.Parameter(torch.ones(WIDTH))

    def forward(self, x):
        b, n, _ = x.shape
        y = self.n1(x)
        q, k, v = (f(y).view(b, n, HEADS, -1).transpose(1, 2) for f in (self.q, self.k, self.v))
        y = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, n, WIDTH)
        x = x + self.s1 * self.o(y)
        return x + self.s2 * self.f2(F.gelu(self.f1(self.n2(x))))


NAMES = {"n1": "norm1", "n2": "norm2", "q": "attention.attention.query", "k": "attention.attention.key", "v": "attention.attention.value",
         "o": "attention.output.dense", "f1": "mlp.fc1", "f2": "mlp.fc2"}


class Dino(nn.Module):
    def __init__(self, numbers) -> None:
        """numbers: name -> array, as in the official safetensors file."""
        super().__init__()
        self.patch = nn.Conv2d(3, WIDTH, PATCH, PATCH)
        self.first = nn.Parameter(torch.zeros(1, 1, WIDTH))
        self.place = nn.Parameter(torch.zeros(1, 1370, WIDTH))
        self.blocks, self.norm = nn.ModuleList(Block() for _ in range(DEPTH)), nn.LayerNorm(WIDTH, eps=1e-6)
        state = {"patch.weight": "embeddings.patch_embeddings.projection.weight", "patch.bias": "embeddings.patch_embeddings.projection.bias",
                 "first": "embeddings.cls_token", "place": "embeddings.position_embeddings", "norm.weight": "layernorm.weight", "norm.bias": "layernorm.bias"}
        for i in range(DEPTH):
            state |= {f"blocks.{i}.{a}.{p}": f"encoder.layer.{i}.{b}.{p}" for a, b in NAMES.items() for p in ("weight", "bias")}
            state |= {f"blocks.{i}.s{j}": f"encoder.layer.{i}.layer_scale{j}.lambda1" for j in (1, 2)}
        self.load_state_dict({k: torch.from_numpy(np.asarray(numbers[v], np.float32)) for k, v in state.items()})
        self.eval()

    def forward(self, x):
        """x: pictures, RGB, 0 to 1, sides a multiple of 14 -> (whole-picture vector, one vector per patch as b, h, w, WIDTH)"""
        x = (x - x.new_tensor(MEAN)[:, None, None]) / x.new_tensor(STD)[:, None, None]
        y = self.patch(x)
        h, w = y.shape[2:]
        side = int((self.place.shape[1] - 1) ** 0.5)
        place = self.place[:, 1:].reshape(1, side, side, WIDTH).permute(0, 3, 1, 2)
        if (h, w) != (side, side):
            place = F.interpolate(place, size=(h, w), mode="bicubic", align_corners=False)
        y = (y + place).flatten(2).transpose(1, 2)
        y = torch.cat([(self.first + self.place[:, :1]).expand(len(y), -1, -1), y], 1)
        for b in self.blocks:
            y = b(y)
        y = self.norm(y)
        return y[:, 0], y[:, 1:].reshape(-1, h, w, WIDTH)


def short(first, patches):
    """What the naming model gets: the whole-picture vector, the average, and the average of the middle half where the part is."""
    h, w = patches.shape[1:3]
    return torch.cat([first, patches.mean((1, 2)), patches[:, h // 4:h - h // 4, w // 4:w - w // 4].mean((1, 2))], 1)
