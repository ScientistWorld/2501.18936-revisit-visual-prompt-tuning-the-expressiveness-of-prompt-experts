"""VPT-Deep and VAPT on a frozen ViT-B/16 (ImageNet-21k), following the authors' released code
(github.com/Minhchuyentoancbn/VAPT, src/models/vit_prompt/vit.py).

kinds:
  vpt    -- VPT-Deep: static learnable prompts prepended after [CLS] in every block.
  vapt   -- VAPT: static prompts in the first VPT_DEPTH blocks, then in every later block the
            prompts are generated from that block's input image tokens by
            LayerNorm -> channel-wise conv (one KxK kernel shared by all channels) -> Dropout2d
            -> token-wise projector (Linear over the H'W' positions, zero-initialised)
            -> shared residual feature projector x + W2 relu(W1 x)  (paper Eq. 8-12).
  linear -- frozen backbone, classification head only.
  full   -- full fine-tuning (used only as the brute-force check).
"""
import math
from functools import reduce
from operator import mul
from typing import Dict

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file

BACKBONE_ARCH = "vit_base_patch16_224"
BACKBONE_PATH = "/home/user/data/downloads/vit_base_patch16_224.orig_in21k/model.safetensors"
KINDS = ("vpt", "vapt", "linear", "full")


class ChannelWiseConv2d(nn.Module):
    """A single KxK kernel reused for every channel (released code: torch.randn init)."""

    def __init__(self, kernel_size: int) -> None:
        super().__init__()
        self.kernel_size = kernel_size
        self.kernel = nn.Parameter(torch.randn(1, 1, kernel_size, kernel_size))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        k = self.kernel.expand(x.size(1), 1, self.kernel_size, self.kernel_size)
        return F.conv2d(x, k.to(x.dtype), groups=x.size(1))


class PromptDownSample(nn.Module):
    """Channel-wise convolution + token-wise projectors (paper Eq. 8-10)."""

    def __init__(self, grid: int, num_tokens: int, kernel: int) -> None:
        super().__init__()
        self.conv = ChannelWiseConv2d(kernel)
        self.dropout = nn.Dropout2d(0.1)
        out = grid - kernel + 1
        if out <= 0:
            raise ValueError("kernel larger than the patch grid")
        self.linear = nn.Linear(out * out, num_tokens)
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: [B, C, H, W]
        b, c = x.shape[:2]
        x = self.dropout(self.conv(x))
        return self.linear(x.reshape(b, c, -1))  # [B, C, num_tokens]


class PromptMLP(nn.Module):
    """Shared feature projector g (paper Eq. 11), applied residually as in the released code."""

    def __init__(self, dim: int, hidden: int, dropout: float) -> None:
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden, bias=False)
        self.fc2 = nn.Linear(hidden, dim, bias=False)
        self.dropout = dropout

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.dropout(F.relu(self.fc1(x)), p=self.dropout, training=self.training)
        return x + self.fc2(h)


class PromptedViT(nn.Module):
    def __init__(
        self,
        kind: str,
        num_classes: int = 100,
        num_tokens: int = 10,
        hidden_dim: int = 8,
        kernel: int = 2,
        prompt_dropout: float = 0.1,
        mlp_dropout: float = 0.1,
        vpt_depth: int = 1,
        backbone_path: str = BACKBONE_PATH,
    ) -> None:
        super().__init__()
        if kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}")
        self.kind = kind
        self.backbone = timm.create_model(BACKBONE_ARCH, pretrained=False, num_classes=0)
        self.backbone.load_state_dict(load_file(backbone_path), strict=True)
        for p in self.backbone.parameters():
            p.requires_grad = kind == "full"

        dim = self.backbone.embed_dim
        depth = len(self.backbone.blocks)
        grid = self.backbone.patch_embed.grid_size[0]
        patch = self.backbone.patch_embed.patch_size
        self.num_tokens = num_tokens if kind in ("vpt", "vapt") else 0

        # classification head: released code's MLP head (kaiming fan_out, prior-prob bias)
        self.head = nn.Linear(dim, num_classes)
        nn.init.kaiming_normal_(self.head.weight, a=0, mode="fan_out")
        nn.init.constant_(self.head.bias, -math.log((1 - 0.01) / 0.01))

        self.prompt_dropout = nn.Dropout(prompt_dropout)
        val = math.sqrt(6.0 / float(3 * reduce(mul, patch, 1) + dim))
        if kind == "vpt":
            self.prompts = nn.Parameter(torch.empty(depth, num_tokens, dim))
            nn.init.uniform_(self.prompts, -val, val)
        elif kind == "vapt":
            self.vpt_depth = max(1, vpt_depth)
            self.prompts = nn.Parameter(torch.empty(self.vpt_depth, num_tokens, dim))
            nn.init.uniform_(self.prompts, -val, val)
            n_adaptive = depth - self.vpt_depth
            self.prompt_norm = nn.ModuleList([nn.LayerNorm(dim) for _ in range(n_adaptive)])
            self.prompt_downsample = nn.ModuleList(
                [PromptDownSample(grid, num_tokens, kernel) for _ in range(n_adaptive)]
            )
            self.prompt_mlp = PromptMLP(dim, hidden_dim, mlp_dropout)
            self.grid = grid

    # the frozen backbone always runs in eval mode (released code's train() override)
    def train(self, mode: bool = True):
        super().train(mode)
        if self.kind != "full":
            self.backbone.eval()
        return self

    def _adaptive_prompt(self, layer: int, hidden: torch.Tensor) -> torch.Tensor:
        j = layer - self.vpt_depth
        img = hidden[:, 1 + self.num_tokens:, :]
        b, n, c = img.shape
        x = self.prompt_norm[j](img).permute(0, 2, 1).reshape(b, c, self.grid, self.grid)
        x = self.prompt_downsample[j](x).permute(0, 2, 1)  # [B, num_tokens, C]
        return self.prompt_mlp(x)

    def forward_features(self, images: torch.Tensor) -> torch.Tensor:
        bb = self.backbone
        x = bb.patch_embed(images)
        x = bb._pos_embed(x)
        x = bb.patch_drop(x)
        x = bb.norm_pre(x)
        b = x.shape[0]
        for i, block in enumerate(bb.blocks):
            if self.kind == "vpt":
                p = self.prompt_dropout(self.prompts[i]).unsqueeze(0).expand(b, -1, -1)
            elif self.kind == "vapt":
                if i < self.vpt_depth:
                    p = self.prompt_dropout(self.prompts[i]).unsqueeze(0).expand(b, -1, -1)
                else:
                    p = self._adaptive_prompt(i, x)
            else:
                p = None
            if p is not None:
                start = 1 if i == 0 else 1 + self.num_tokens
                x = torch.cat([x[:, :1], p.to(x.dtype), x[:, start:]], dim=1)
            x = block(x)
        x = bb.norm(x)
        return x[:, 0]

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.head(self.forward_features(images))

    def trainable_state(self) -> Dict[str, torch.Tensor]:
        """Every task-specific tensor (what the evaluator counts as trainable parameters)."""
        return {n: p.detach().float().cpu().contiguous() for n, p in self.named_parameters() if p.requires_grad}
