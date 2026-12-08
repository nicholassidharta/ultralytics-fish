# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""Edge-ready neck and causal temporal modules for fish-transfer detection ablations (Exp 4b & Exp 4c).

All modules use standard, ONNX/TensorRT/RKNN-friendly convolutions, pooling, elementwise ops,
and concatenation (zero GridSample or dynamic control flow) so models benchmark cleanly on
RTX 4070 and port directly to embedded NPUs later in Exp 6 without redesign.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .conv import Conv

__all__ = (
    "BiFPNConcat",
    "CausalP3Gate",
    "CausalStreamingExportWrapper",
    "ECABlock",
    "PlainConvRefineBlock",
    "StripECABlock",
)


class BiFPNConcat(nn.Module):
    """Fast-normalized weighted feature concatenation (BiFPN-style, Tan et al. CVPR 2020).

    Applies learnable positive scalar weights to each input branch before channel concatenation:
        scale_i = N * ReLU(theta_i) / (sum_j ReLU(theta_j) + eps)

    Multiplying by N ensures scale_i == 1.0 at initialization (theta_i = 1.0), preserving
    pretrained YOLO26n activation magnitudes at epoch 0 while allowing the neck to learn how
    strongly to weight fine spatial boundaries (P3) versus whole-fish semantics (P4/P5).
    """

    def __init__(self, dimension: int = 1, num_inputs: int = 2, eps: float = 1e-4):
        super().__init__()
        self.d = int(dimension)
        self.num_inputs = int(num_inputs)
        self.eps = float(eps)
        self.weights = nn.Parameter(torch.ones(self.num_inputs, dtype=torch.float32))

    def forward(self, x: list[torch.Tensor]) -> torch.Tensor:
        w = F.relu(self.weights)
        scale = (len(x) * w) / (w.sum() + self.eps)
        scales = scale.to(dtype=x[0].dtype).unbind(0)
        return torch.cat([xi * s for xi, s in zip(x, scales)], dim=self.d)

    def fuse(self) -> None:
        """Fold learned positive BiFPN weights into scalar constants for zero-overhead inference & ONNX."""
        with torch.no_grad():
            w = F.relu(self.weights.float())
            scale = (self.num_inputs * w) / (w.sum() + self.eps)
            self._fused_scales = tuple(float(s) for s in scale.cpu().tolist())
        self.forward = self.forward_fuse

    def forward_fuse(self, x: list[torch.Tensor]) -> torch.Tensor:
        return torch.cat([xi * s for xi, s in zip(x, self._fused_scales)], dim=self.d)


class ECABlock(nn.Module):
    """Efficient Channel Attention (Wang et al., CVPR 2020) implemented with 4D Conv2d.

    Using Conv2d(1, 1, kernel_size=(1, k)) over shape (B, 1, 1, C) is mathematically identical
    to Conv1d(1, 1, kernel_size=k) over (B, 1, C) while keeping all ops 4D-NCHW friendly for
    ONNX, TensorRT, and INT8 edge NPUs.
    """

    def __init__(self, k_size: int = 3):
        super().__init__()
        k = int(k_size)
        if k % 2 == 0 or k < 1:
            raise ValueError(f"ECA kernel size must be a positive odd integer, got {k_size}")
        self.k_size = k
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv2d(1, 1, kernel_size=(1, k), padding=(0, k // 2), bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, _, _ = x.shape
        y = self.pool(x).reshape(b, 1, 1, c)
        y = torch.sigmoid(self.conv(y)).reshape(b, c, 1, 1)
        return x * y


class StripECABlock(nn.Module):
    """Anisotropic 1x7 + 7x1 Depthwise Strip + ECA residual refinement block for D-TSWFF.

    Bridges narrow chute crossbars and whitewater breaks along horizontal/vertical fish bodies
    (56 px span at P3/8, 112 px span at P4/16), reweights foam vs. fish-texture channels via
    ECA, and projects back through a compact 1x1 bottleneck (<15K total params across P3 + P4).

    Initialized with non-zero gamma=0.1 (avoiding OverlapRefiner's double-zero gradient trap)
    so every layer receives immediate gradients from both one2many and one2one on step 1.
    """

    def __init__(self, c: int, k_strip: int = 7, eca_k: int = 3, bottleneck_ratio: float = 0.25):
        super().__init__()
        c_mid = max(16, int(round(c * bottleneck_ratio)))
        self.dw_h = Conv(c, c, k=(1, int(k_strip)), s=1, g=c, act=False)
        self.dw_v = Conv(c, c, k=(int(k_strip), 1), s=1, g=c, act=False)
        self.act = nn.ReLU(inplace=True)
        self.eca = ECABlock(k_size=eca_k)
        self.pw1 = Conv(c, c_mid, k=1, s=1, act=nn.ReLU(inplace=True))
        self.pw2 = Conv(c_mid, c, k=1, s=1, act=False)
        self.gamma = nn.Parameter(torch.full((1, c, 1, 1), 0.1, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.act(self.dw_h(x) + self.dw_v(x))
        y = self.eca(y)
        y = self.pw2(self.pw1(y))
        return x + self.gamma.to(dtype=x.dtype) * y


class PlainConvRefineBlock(nn.Module):
    """Parameter-matched plain-Conv residual control block for Exp 4b.

    Uses only isotropic 1x1 -> 3x3 -> 1x1 standard Conv blocks (no anisotropic strip kernels,
    no ECA attention, no BiFPN fusion weights) so Exp 4b cleanly tests whether D-TSWFF gains
    come from its strip+ECA+BiFPN inductive bias rather than simply adding ~14K parameters.
    """

    def __init__(self, c: int, c_mid: int | None = None):
        super().__init__()
        if c_mid is None:
            # Match StripECABlock parameter count closely at YOLO26n P3 (c=64) and P4 (c=128).
            c_mid = 13 if c == 64 else 23 if c == 128 else max(8, c // 5)
        self.cv1 = Conv(c, int(c_mid), k=1, s=1, act=nn.ReLU(inplace=True))
        self.cv2 = Conv(int(c_mid), int(c_mid), k=3, s=1, act=nn.ReLU(inplace=True))
        self.cv3 = Conv(int(c_mid), c, k=1, s=1, act=False)
        self.gamma = nn.Parameter(torch.full((1, c, 1, 1), 0.1, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.cv3(self.cv2(self.cv1(x)))
        return x + self.gamma.to(dtype=x.dtype) * y


class CausalP3Gate(nn.Module):
    """Zero-lookahead 1-frame causal temporal P3 gated residual module (D-CausalP3, Exp 4c).

    Fuses the current frame's P3 feature F_t with the previous frame's cached P3 feature F_{t-1}:
        Delta_t = ReLU(BN(DWConv_3x3(Concat(F_t, F_{t-1}))))
        g_t     = sigmoid(Conv_1x1(Delta_t))
        F_tilde = F_t + gamma * g_t * Conv_1x1(Delta_t)

    At clip start (or single-frame fallback when prev_p3 is None), F_{t-1} falls back to
    F_t.detach(), producing a bounded self-consistent update with zero future-frame leakage.
    """

    def __init__(self, c: int):
        super().__init__()
        self.c = int(c)
        self.dw = Conv(2 * self.c, 2 * self.c, k=3, s=1, g=2 * self.c, act=nn.ReLU(inplace=True))
        self.gate = nn.Conv2d(2 * self.c, self.c, kernel_size=1, bias=True)
        self.val = nn.Conv2d(2 * self.c, self.c, kernel_size=1, bias=True)
        self.gamma = nn.Parameter(torch.full((1, self.c, 1, 1), 0.1, dtype=torch.float32))
        self._init_gate()

    def _init_gate(self) -> None:
        # Gentle non-zero initialization: preserves pretrained P3 at epoch 0 while guaranteeing
        # immediate non-zero gradients to dw, gate, val, and gamma on step 1.
        nn.init.normal_(self.val.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.val.bias)
        nn.init.zeros_(self.gate.bias)

    def forward(self, x: torch.Tensor, prev_p3: torch.Tensor | None = None) -> torch.Tensor:
        if prev_p3 is None:
            prev_p3 = x.detach()
        delta = self.dw(torch.cat((x, prev_p3), dim=1))
        g = torch.sigmoid(self.gate(delta))
        v = self.val(delta)
        return x + self.gamma.to(dtype=x.dtype) * g * v


class CausalStreamingExportWrapper(nn.Module):
    """Stateless 2-input / 2-output ONNX export wrapper for D-CausalP3 streaming deployment.

    Inputs:
        images  (B, 3, H, W): Current RGB frame I_t.
        prev_p3 (B, C, H/8, W/8): Cached raw P3 feature F_{t-1} from the previous frame.
    Outputs:
        output0 (B, max_det, 6): End-to-end detections for frame I_t.
        curr_p3 (B, C, H/8, W/8): Current raw P3 feature F_t to feed as prev_p3 on frame t+1.
    """

    def __init__(self, model: nn.Module):
        super().__init__()
        if not getattr(model, "has_causal_p3", False):
            raise ValueError("CausalStreamingExportWrapper requires a model containing CausalP3Gate")
        self.model = model

    def forward(self, images: torch.Tensor, prev_p3: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.model._predict_once(images, prev_p3=prev_p3, return_p3=True)
