"""
Content-Weighted Image Compression — Model Definitions.

Implements the architecture from:
    Li et al., "Learning Convolutional Networks for Content-Weighted
    Image Compression", CVPR 2018.
    https://arxiv.org/abs/1703.10553

Components:
    - Encoder: Convolutional analysis transform with binarization.
    - Decoder: Convolutional synthesis transform with pixel shuffle.
    - ImportanceMapNetwork: Spatial bit-allocation predictor.
    - Binarizer: Differentiable thresholding via straight-through estimator.
    - Mask: Channel-wise spatial masking based on importance levels (Eq. 5-7).
"""

from typing import Tuple, Union

import torch
import torch.nn.functional as F
from torch import nn


# ---------------------------------------------------------------------------
# Binarizer  (Eq. 1-3)
# ---------------------------------------------------------------------------

class Binarizer(torch.autograd.Function):
    """Differentiable binarization via straight-through estimator (STE).

    Forward (Eq. 1):
        output = 1.0 if input > 0.5 else 0.0

    Backward (Eq. 2-3, proxy B̃):
        B̃'(e) = 1 if 0 <= e <= 1 else 0
        (clipped STE)
    """

    @staticmethod
    def forward(ctx, input: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(input)
        return (input > 0.5).to(input.dtype)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> torch.Tensor:
        (input,) = ctx.saved_tensors
        # Eq. (3): gradient 1 where 0 <= e <= 1, else 0.
        grad_input = grad_output * ((input >= 0.0) & (input <= 1.0)).to(grad_output.dtype)
        return grad_input


def bin_values(x: torch.Tensor) -> torch.Tensor:
    """Apply differentiable binarization to a tensor in [0, 1]."""
    return Binarizer.apply(x)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def conv(ni, nf, ks=3, stride=1, padding=1, **kwargs) -> nn.Conv2d:
    layer = nn.Conv2d(ni, nf, kernel_size=ks, stride=stride, padding=padding, **kwargs)
    nn.init.kaiming_normal_(layer.weight)
    nn.init.zeros_(layer.bias)
    return layer


class Lambda(nn.Module):
    def __init__(self, func):
        super().__init__()
        self.func = func

    def forward(self, x):
        return self.func(x)


# ---------------------------------------------------------------------------
# Residual Block  (Fig. 8; no batch norm per Sec. 3.1.1)
# ---------------------------------------------------------------------------

class ResBlock(nn.Module):
    """Conv -> ReLU -> Conv -> (+x).  No batch norm (paper Sec. 3.1.1)."""

    def __init__(self, ni: int, nh: int | None = None):
        super().__init__()
        nh = nh or ni
        self.conv1 = conv(ni, nh)
        self.conv2 = conv(nh, ni)

    def forward(self, x):
        return x + self.conv2(F.relu(self.conv1(x)))


# ---------------------------------------------------------------------------
# Encoder  (Table 1)
# ---------------------------------------------------------------------------

class Encoder(nn.Module):
    """Architecture (Table 1, 128×128 input):
        Input 3×128×128
        8×8×128 conv pad 2 stride 4  -> 128×32×32
        ResBlock(128)
        4×4×256 conv pad 1 stride 2  -> 256×16×16
        ResBlock(256)
        ResBlock(256)                -> f(x)  [intermediate, 256×16×16]
        1×1×n conv -> Sigmoid -> Binarizer

    Note: paper says every conv except the last is followed by ReLU.
    """

    def __init__(self, num_features: int = 64, return_imp_map: bool = False):
        super().__init__()
        self.num_features = num_features
        self.return_imp_map = return_imp_map

        self.stem = nn.Sequential(
            conv(3, 128, ks=8, stride=4, padding=2),
            nn.ReLU(),
            ResBlock(128),
            conv(128, 256, ks=4, stride=2, padding=1),
            nn.ReLU(),
            ResBlock(256),
            ResBlock(256),
        )

        self.head = nn.Sequential(
            conv(256, num_features, ks=1, stride=1, padding=0),
            nn.Sigmoid(),
            Lambda(bin_values),
        )

        # Importance map network (Sec. 3.1.3): 3 conv layers on f(x)
        self.imp_map_extractor = None
        if return_imp_map:
            self.imp_map_extractor = nn.Sequential(
                conv(256, 128), nn.ReLU(),
                conv(128, 128), nn.ReLU(),
                conv(128, 1), nn.Sigmoid(),
            )
            nn.init.xavier_normal_(self.imp_map_extractor[4].weight)

        nn.init.xavier_normal_(self.head[0].weight)

    def extra_repr(self) -> str:
        params = sum(p.numel() for p in self.parameters())
        return f"num_features={self.num_features}, params={params:,}"

    def forward(self, x):
        stem_out = self.stem(x)
        binary_features = self.head(stem_out)
        if self.return_imp_map:
            imp_map = self.imp_map_extractor(stem_out)
            return binary_features, imp_map
        return binary_features


# ---------------------------------------------------------------------------
# Decoder  (Table 2)
# ---------------------------------------------------------------------------

class Decoder(nn.Module):
    """Symmetric synthesis transform (Table 2).

    Input n×16×16
    1×1×512 conv -> ReLU
    ResBlock(512) -> ReLU
    ResBlock(512) -> ReLU
    DepthToSpace stride 2  (512 -> 128 ch, 2x)  -> 128×32×32
    3×3×256 conv -> ReLU
    ResBlock(256) -> ReLU
    DepthToSpace stride 4  (256 -> 16 ch, 4x)   -> 16×64×64
    3×3×32 conv -> ReLU
    3×3×3 conv (no activation)
    """

    def __init__(self, num_features: int = 64):
        super().__init__()
        self.decoder = nn.Sequential(
            conv(num_features, 512, ks=1, stride=1, padding=0),
            nn.ReLU(),
            ResBlock(512),
            nn.ReLU(),
            ResBlock(512),
            nn.ReLU(),
            nn.PixelShuffle(2),          # 512 -> 128 ch, 2x
            conv(128, 256),
            nn.ReLU(),
            ResBlock(256),
            nn.ReLU(),
            nn.PixelShuffle(4),          # 256 -> 16 ch, 4x
            conv(16, 32),
            nn.ReLU(),
            conv(32, 3),
        )

    def extra_repr(self) -> str:
        params = sum(p.numel() for p in self.parameters())
        return f"params={params:,}"

    def forward(self, x):
        return self.decoder(x)


# ---------------------------------------------------------------------------
# Mask  (Eq. 5-7)  — FIXED
# ---------------------------------------------------------------------------

class Mask(torch.autograd.Function):
    """Channel-wise spatial masking based on importance levels.

    Paper Eq. (5):
        m_{kij} = 1  if  k <= (n/L) * Q(p_{ij})  else 0
    Paper Eq. (6) (equivalent, removing Q):
        m_{kij} = 1  if  ceil(kL/n) < L*p_{ij} + 1  else 0
    Paper Eq. (7) — STE gradient:
        dm_{kij}/dp_{ij} = L  if  L*p_{ij} - 1 <= ceil(kL/n) < L*p_{ij} + 2
                           0  otherwise

    With L = n (our default), Eq. (6) simplifies to  k < n*p + 1, i.e.
        k <= floor(n*p).  We keep the general L for fidelity.
    """

    @staticmethod
    def forward(ctx, p, num_features, L):
        ctx.save_for_backward(p)
        ctx.n, ctx.L = num_features, L
        k = torch.arange(num_features, device=p.device, dtype=p.dtype).view(1, -1, 1, 1)
        # Eq. (6): ceil(kL/n) < L*p + 1
        return (torch.ceil(k * L / num_features) < L * p + 1.0).to(p.dtype)

    @staticmethod
    def backward(ctx, g):
        (p,) = ctx.saved_tensors
        n, L = ctx.n, ctx.L
        k = torch.arange(n, device=p.device, dtype=p.dtype).view(1, -1, 1, 1)
        c = torch.ceil(k * L / n)
        band = ((c >= L * p - 1.0) & (c < L * p + 2.0)).to(g.dtype)   # Eq. (7)
        return (g * band).sum(dim=1, keepdim=True) * L, None, None


def generate_mask(importance_map: torch.Tensor, num_features: int, L: int | None = None) -> torch.Tensor:
    """Generate a channel-wise binary mask from a continuous importance map.

    Args:
        importance_map: (N, 1, H, W) in [0, 1].
        num_features:  n.
        L: importance levels. Defaults to n (so n mod L == 0).
    """
    if L is None:
        L = num_features
    return Mask.apply(importance_map, num_features, L)

# def generate_mask(p, num_features, L=None):
#     L = L or num_features
#     k = torch.arange(num_features, device=p.device, dtype=p.dtype).view(1, -1, 1, 1)
#     # hard part (used in forward, detached) + soft ramp for gradient
#     hard = (torch.ceil(k * L / num_features) < L * p + 1.0).to(p.dtype)
#     ramp = torch.clamp(L * p + 1.0 - torch.ceil(k * L / num_features), 0.0, 1.0)
#     return hard.detach() + (ramp - ramp.detach())   # STE with soft backward