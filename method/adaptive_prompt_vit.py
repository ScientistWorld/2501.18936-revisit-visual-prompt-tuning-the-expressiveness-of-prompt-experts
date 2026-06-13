import math
from dataclasses import dataclass
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import timm


@dataclass
class PromptConfig:
    kind: str
    prompt_tokens: int
    hidden_dim: int = 16
    kernel_size: int = 2
    dropout: float = 0.1
    vpt_depth: int = 1


class SharedChannelConv2d(nn.Module):
    """One spatial kernel reused for every channel, matching VAPT's channel-wise convolution."""

    def __init__(self, kernel_size: int, padding: int = 0) -> None:
        super().__init__()
        self.kernel_size = kernel_size
        self.padding = padding
        self.kernel = nn.Parameter(torch.randn(1, 1, kernel_size, kernel_size) * 0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        channels = x.shape[1]
        kernel = self.kernel.expand(channels, 1, self.kernel_size, self.kernel_size)
        return F.conv2d(x, kernel, groups=channels, padding=self.padding)


class AdaptivePromptBlock(nn.Module):
    def __init__(self, grid_size: Tuple[int, int], embed_dim: int, num_prompts: int, hidden_dim: int, kernel_size: int) -> None:
        super().__init__()
        self.grid_size = grid_size
        self.norm = nn.LayerNorm(embed_dim)
        self.conv = SharedChannelConv2d(kernel_size)
        conv_h = grid_size[0] - kernel_size + 1
        conv_w = grid_size[1] - kernel_size + 1
        if conv_h <= 0 or conv_w <= 0:
            raise ValueError("Kernel size is too large for the ViT patch grid")
        self.token_projector = nn.Linear(conv_h * conv_w, num_prompts)
        nn.init.zeros_(self.token_projector.weight)
        nn.init.zeros_(self.token_projector.bias)
        self.feature_projector = None

    def forward(self, image_tokens: torch.Tensor, feature_projector: nn.Module) -> torch.Tensor:
        batch, num_tokens, channels = image_tokens.shape
        height, width = self.grid_size
        if num_tokens != height * width:
            raise ValueError(f"Expected {height * width} image tokens, got {num_tokens}")
        x = self.norm(image_tokens).transpose(1, 2).reshape(batch, channels, height, width)
        x = self.conv(x)
        x = x.reshape(batch, channels, -1)
        x = self.token_projector(x).transpose(1, 2)
        return feature_projector(x)


class ResidualPromptMLP(nn.Module):
    """Shared feature projector used by the authors' released VAPT code path."""

    def __init__(self, embed_dim: int, hidden_dim: int, dropout: float) -> None:
        super().__init__()
        self.fc1 = nn.Linear(embed_dim, hidden_dim, bias=False)
        self.act = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden_dim, embed_dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.fc2(self.dropout(self.act(self.fc1(x))))


class PromptedVisionTransformer(nn.Module):
    def __init__(
        self,
        cfg: PromptConfig,
        num_classes: int = 100,
        model_name: str = "deit_tiny_patch16_224.fb_in1k",
        checkpoint_path: str = "/home/user/data/downloads/deit_tiny_patch16_224.fb_in1k/model.safetensors",
    ) -> None:
        super().__init__()
        if cfg.kind not in {"vpt", "vapt"}:
            raise ValueError("cfg.kind must be 'vpt' or 'vapt'")
        self.cfg = cfg
        self.backbone = timm.create_model(model_name, pretrained=False, checkpoint_path=checkpoint_path)
        embed_dim = self.backbone.embed_dim
        depth = len(self.backbone.blocks)
        grid_size = self.backbone.patch_embed.grid_size

        for param in self.backbone.parameters():
            param.requires_grad = False

        self.backbone.head = nn.Linear(embed_dim, num_classes)
        self.backbone.head.weight.requires_grad = True
        self.backbone.head.bias.requires_grad = True

        bound = math.sqrt(6.0 / float(3 * 16 * 16 + embed_dim))
        if cfg.kind == "vpt":
            self.static_prompts = nn.Parameter(torch.empty(depth, cfg.prompt_tokens, embed_dim))
            nn.init.uniform_(self.static_prompts, -bound, bound)
            self.adaptive_blocks = nn.ModuleList()
            self.feature_projector = nn.Identity()
        else:
            # The released VAPT implementation seeds the first block with static prompts, then
            # replaces prompts adaptively in later ViT blocks.
            static_depth = max(1, cfg.vpt_depth)
            self.static_prompts = nn.Parameter(torch.empty(static_depth, cfg.prompt_tokens, embed_dim))
            nn.init.uniform_(self.static_prompts, -bound, bound)
            adaptive_depth = depth - static_depth
            self.feature_projector = ResidualPromptMLP(embed_dim, cfg.hidden_dim, cfg.dropout)
            self.adaptive_blocks = nn.ModuleList(
                [
                    AdaptivePromptBlock(grid_size, embed_dim, cfg.prompt_tokens, cfg.hidden_dim, cfg.kernel_size)
                    for _ in range(adaptive_depth)
                ]
            )

    def trainable_parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def total_parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def _prepare_tokens(self, images: torch.Tensor) -> torch.Tensor:
        x = self.backbone.patch_embed(images)
        x = self.backbone._pos_embed(x)
        x = self.backbone.patch_drop(x)
        return self.backbone.norm_pre(x)

    def _image_tokens(self, hidden: torch.Tensor) -> torch.Tensor:
        patch_tokens = self.backbone.patch_embed.num_patches
        if hidden.shape[1] == patch_tokens + 1:
            return hidden[:, 1:, :]
        return hidden[:, 1 + self.cfg.prompt_tokens :, :]

    def _block_prompt(self, layer_idx: int, hidden: torch.Tensor) -> torch.Tensor:
        batch = hidden.shape[0]
        if self.cfg.kind == "vpt":
            return self.static_prompts[layer_idx].unsqueeze(0).expand(batch, -1, -1)
        if layer_idx < self.static_prompts.shape[0]:
            return self.static_prompts[layer_idx].unsqueeze(0).expand(batch, -1, -1)
        image_tokens = self._image_tokens(hidden)
        return self.adaptive_blocks[layer_idx - self.static_prompts.shape[0]](image_tokens, self.feature_projector)

    def forward_features(self, images: torch.Tensor) -> torch.Tensor:
        hidden = self._prepare_tokens(images)
        for idx, block in enumerate(self.backbone.blocks):
            prompt = self._block_prompt(idx, hidden)
            hidden = torch.cat([hidden[:, :1, :], prompt, self._image_tokens(hidden)], dim=1)
            hidden = block(hidden)
        hidden = self.backbone.norm(hidden)
        return hidden[:, 0]

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        features = self.forward_features(images)
        features = self.backbone.head_drop(features)
        return self.backbone.head(features)

    def parameter_report(self) -> Dict[str, float]:
        total = self.total_parameter_count()
        trainable = self.trainable_parameter_count()
        return {
            "trainable_params": float(trainable),
            "total_params": float(total),
            "tuned_percent": 100.0 * float(trainable) / float(total),
            "prompt_tokens": float(self.cfg.prompt_tokens),
        }
