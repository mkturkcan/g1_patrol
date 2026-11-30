"""CityWalker (Liu et al., "CityWalker: Learning Embodied Urban Navigation from Web-Scale Videos", CVPR 2025): a
waypoint predictor trained on about 2,000 hours of city walking and driving videos, here re-implemented for inference
from the description and weights of the ``ai4ce/citywalker`` port (``model.safetensors``; loaded strictly, no remote
code).

The model encodes the last five frames (1 s apart) with DINOv2 ViT-B/14 (class token per frame) and a token of the
past positions and the target (polar Fourier features), runs a 16-layer transformer over the six tokens and predicts
five future positions (cumulative, in units of the training videos' mean step of about 1 m per second) and an
"arrived" logit.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torchvision.transforms.functional as TF


class PolarEmbedding(nn.Module):
    def __init__(self, num_freqs: int = 6, include_input: bool = True):
        super().__init__()
        self.include_input = include_input
        self.register_buffer("freq_bands", 2.0 ** torch.linspace(0, num_freqs - 1, num_freqs))
        self.out_dim = (2 if include_input else 0) + 4 * num_freqs

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        x, y = coords[..., 0], coords[..., 1]
        r = torch.sqrt(x * x + y * y).unsqueeze(-1)
        theta = torch.atan2(y, x).unsqueeze(-1)
        fb = self.freq_bands.view(1, 1, -1)
        parts = ([r, theta] if self.include_input else []) + [torch.sin(theta * fb), torch.cos(theta * fb),
                                                               torch.sin(r * fb), torch.cos(r * fb)]
        return torch.cat(parts, dim=-1)


class _PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_seq_len: int):
        super().__init__()
        pe = torch.zeros(max_seq_len, d_model)
        pos = torch.arange(0, max_seq_len, dtype=torch.float).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2], pe[:, 1::2] = torch.sin(pos * div), torch.cos(pos * div)
        self.register_buffer("pos_enc", pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pos_enc[:, : x.size(1)]


class _Predictor(nn.Module):
    def __init__(self, dim: int, seq_len: int, heads: int, layers: int, ff: int):
        super().__init__()
        self.positional_encoding = _PositionalEncoding(dim, seq_len)
        layer = nn.TransformerEncoderLayer(dim, heads, ff * dim, activation="gelu", batch_first=True, norm_first=True)
        self.sa_layer = layer  # (a key of the checkpoint; the stack below holds its own copies)
        self.sa_decoder = nn.TransformerEncoder(layer, num_layers=layers, enable_nested_tensor=False)

    def forward(self, x):
        return self.sa_decoder(self.positional_encoding(x))


class CityWalkerNet(nn.Module):
    """Inference network with the parameter names of the checkpoint."""

    def __init__(self, context: int = 5, horizon: int = 5, dim: int = 768, heads: int = 8, layers: int = 16, ff: int = 4):
        super().__init__()
        from transformers import Dinov2Config, Dinov2Model

        self.context, self.horizon = context, horizon
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        # DINOv2 ViT-B/14 (facebook/dinov2-base)
        self.obs_encoder = Dinov2Model(Dinov2Config(hidden_size=768, num_hidden_layers=12, num_attention_heads=12,
                                                    mlp_ratio=4, patch_size=14, image_size=518))
        self.cord_embedding = PolarEmbedding(6, True)
        self.compress_goal_enc = nn.Linear(self.cord_embedding.out_dim * (context + 1), dim)
        self.predictor = _Predictor(dim, context + 1, heads, layers, ff)
        self.predictor_mlp = nn.Sequential(nn.Linear((context + 1) * dim, 256), nn.ReLU(), nn.Linear(256, 128), nn.ReLU(),
                                           nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 32))
        self.wp_predictor = nn.Linear(32, horizon * 2)
        self.arrive_predictor = nn.Linear(32, 1)

    @classmethod
    def load(cls, path: str, device: str = "cpu") -> "CityWalkerNet":
        from safetensors.torch import load_file

        net = cls()
        missing, unexpected = net.load_state_dict(load_file(path), strict=False)
        missing = [k for k in missing if not k.startswith("predictor.sa_layer.")]
        if missing or unexpected:
            raise RuntimeError(f"CityWalker weights do not match: missing {missing[:5]}, unexpected {unexpected[:5]}")
        return net.to(device).eval()

    @torch.inference_mode()
    def forward(self, images: torch.Tensor, coords: torch.Tensor):
        """images (B, 5, 3, H, W) in [0, 1]; coords (B, 6, 2): five past positions and the target in the current
        body frame, in step units. Returns waypoints (B, 5, 2) in step units and arrive logits (B, 1)."""
        b, t, _, h, w = images.shape
        x = (images.reshape(b * t, 3, h, w) - self.mean) / self.std
        x = TF.resize(TF.center_crop(x, [400, 400]), [392, 392], antialias=True)
        obs = self.obs_encoder(pixel_values=x).last_hidden_state[:, 0].view(b, t, -1)
        goal = self.compress_goal_enc(self.cord_embedding(coords).reshape(b, -1)).view(b, 1, -1)
        features = self.predictor(torch.cat([obs, goal], dim=1))
        out = self.predictor_mlp(features.reshape(b, -1))
        return torch.cumsum(self.wp_predictor(out).view(b, self.horizon, 2), dim=1), self.arrive_predictor(out)
