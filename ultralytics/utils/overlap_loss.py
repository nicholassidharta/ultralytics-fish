"""Overlap-target construction and auxiliary losses for train17 pilot and Exp 3a D-loss-only."""
import torch
import torch.nn as nn
import torch.nn.functional as F


def overlap_targets(batch, logits):
    """Area average overlaps of final normalized xywh boxes, excluding invalid pixels."""
    b, channels, gh, gw = logits.shape
    if channels != 1:
        raise ValueError("Expected one gate-logit channel")
    valid = batch["overlap_valid_mask"].to(device=logits.device, dtype=torch.float32)
    if valid.ndim == 3:
        valid = valid.unsqueeze(1)
    if valid.ndim != 4 or valid.shape[:2] != (b, 1):
        raise ValueError("A transformed [B,1,H,W] valid mask is required")
    h, w = valid.shape[-2:]
    if tuple(batch["img"].shape[-2:]) != (h, w):
        raise ValueError("Valid mask and input dimensions differ")
    boxes = batch["bboxes"].to(device=logits.device, dtype=torch.float32)
    ids = batch["batch_idx"].to(device=logits.device, dtype=torch.long).view(-1)
    if boxes.shape != (ids.numel(), 4) or torch.any((ids < 0) | (ids >= b)):
        raise ValueError("Invalid batch boxes or image indices")
    scale = boxes.new_tensor([w, h])
    lo = torch.floor((boxes[:, :2] - boxes[:, 2:] / 2) * scale).long()
    hi = torch.ceil((boxes[:, :2] + boxes[:, 2:] / 2) * scale).long()
    lo[:, 0].clamp_(0, w); hi[:, 0].clamp_(0, w)
    lo[:, 1].clamp_(0, h); hi[:, 1].clamp_(0, h)
    keep = (hi[:, 0] > lo[:, 0]) & (hi[:, 1] > lo[:, 1])
    lo, hi, ids = lo[keep], hi[keep], ids[keep]
    diff = torch.zeros((b, h + 1, w + 1), device=logits.device, dtype=torch.int32)
    ones = torch.ones_like(ids, dtype=diff.dtype)
    for y, x, value in ((lo[:, 1], lo[:, 0], ones), (hi[:, 1], hi[:, 0], ones),
                        (lo[:, 1], hi[:, 0], -ones), (hi[:, 1], lo[:, 0], -ones)):
        diff.index_put_((ids, y, x), value, accumulate=True)
    covered = (diff.cumsum(1).cumsum(2)[:, :h, :w] >= 2).unsqueeze(1).float()
    valid = valid.clamp(0, 1)
    valid_grid = F.interpolate(valid, size=(gh, gw), mode="area")
    positive_grid = F.interpolate(covered * valid, size=(gh, gw), mode="area")
    target = positive_grid / valid_grid.clamp_min(1e-12)
    return target, valid_grid


class OverlapCriterion:
    """Add one auxiliary term; the caller supplies the normal E2ELoss instance."""

    def __init__(self, detection_loss, positive_weight, coefficient=0.1):
        if not 0 < positive_weight <= 20:
            raise ValueError("Positive weight must be fixed from training data and in (0, 20]")
        self.detection_loss = detection_loss
        self.positive_weight = float(positive_weight)
        self.coefficient = float(coefficient)

    def __call__(self, preds, batch):
        raw = preds[1] if isinstance(preds, tuple) else preds
        logits = raw["overlap_logits"]
        detection_preds = {k: v for k, v in raw.items() if k not in ("overlap_logits", "overlap_offset_magnitude")}
        detection, detached = self.detection_loss(detection_preds, batch)
        target, valid = overlap_targets(batch, logits)
        element = F.binary_cross_entropy_with_logits(logits.float(), target,
                    pos_weight=logits.new_tensor(self.positive_weight, dtype=torch.float32), reduction="none")
        raw_loss = (element * valid).sum() / valid.sum().clamp_min(1.0)
        scaled = raw_loss * self.coefficient
        if "overlap_offset_magnitude" in raw:
            self.monitor = {"gate_positive_rate": (logits.detach().sigmoid() >= 0.5).float().mean(),
                            "offset_magnitude": raw["overlap_offset_magnitude"].detach()}
        # The baseline multiplies each loss component by batch size before summation.
        return (torch.cat((detection, raw_loss.detach().new_zeros(1), (scaled * logits.shape[0]).reshape(1))),
                torch.cat((detached, raw_loss.detach().reshape(1), scaled.detach().reshape(1))))

    def update(self):
        """Keep the original end-to-end schedule."""
        return self.detection_loss.update()

    def set_updates(self, updates: int):
        """Restore end-to-end schedule counter."""
        if hasattr(self.detection_loss, "set_updates"):
            return self.detection_loss.set_updates(updates)

    def state_dict(self):
        """Serialize inner detection loss schedule state."""
        return {"detection_loss": self.detection_loss.state_dict()} if hasattr(self.detection_loss, "state_dict") else {}

    def load_state_dict(self, state):
        """Restore inner detection loss schedule state."""
        if state and "detection_loss" in state and hasattr(self.detection_loss, "load_state_dict"):
            self.detection_loss.load_state_dict(state["detection_loss"])


class TrainingOnlyOverlapCriterion:
    """Training-only 0.1x auxiliary overlap BCE attached to standard Detect P3 features (D-loss-only).

    Intentionally implemented as a plain Python object (NOT nn.Module) so attaching it as
    `model.criterion` never modifies `model.state_dict()`, parameter counts, or ONNX export.
    Its compact 1x1 probe (matching OverlapRefiner's reduce->gate capacity: c -> max(16, c//4) -> 1)
    is optimized exclusively during training and discarded completely at inference (0.00 ms cost).
    """

    def __init__(self, detection_loss, p3_channels: int, positive_weight: float = 20.0, coefficient: float = 0.1, device=None):
        if not 0 < positive_weight <= 20:
            raise ValueError("Positive weight must be fixed from training data and in (0, 20]")
        self.detection_loss = detection_loss
        self.positive_weight = float(positive_weight)
        self.coefficient = float(coefficient)
        reduced = max(16, int(p3_channels) // 4)
        self.probe = nn.Sequential(
            nn.Conv2d(int(p3_channels), reduced, 1),
            nn.Conv2d(reduced, 1, 1),
        )
        if device is not None:
            self.probe = self.probe.to(device)
        self.monitor = {}

    def parameters(self):
        return self.probe.parameters()

    def named_parameters(self, prefix: str = "aux_overlap_probe"):
        for name, param in self.probe.named_parameters():
            yield f"{prefix}.{name}", param

    def __call__(self, preds, batch):
        raw = preds[1] if isinstance(preds, tuple) else preds
        detection, detached = self.detection_loss(raw, batch)
        # Extract P3 feature map from one2many branch (retains full gradients into Neck + Backbone).
        o2m = raw["one2many"] if "one2many" in raw else raw
        p3_feat = o2m["feats"][0]
        if next(self.probe.parameters()).device != p3_feat.device:
            self.probe = self.probe.to(p3_feat.device)
        logits = self.probe(p3_feat.float())
        target, valid = overlap_targets(batch, logits)
        element = F.binary_cross_entropy_with_logits(
            logits.float(),
            target,
            pos_weight=logits.new_tensor(self.positive_weight, dtype=torch.float32),
            reduction="none",
        )
        raw_loss = (element * valid).sum() / valid.sum().clamp_min(1.0)
        scaled = raw_loss * self.coefficient
        self.monitor = {"gate_positive_rate": (logits.detach().sigmoid() >= 0.5).float().mean()}
        return (
            torch.cat((detection, raw_loss.detach().new_zeros(1), (scaled * logits.shape[0]).reshape(1))),
            torch.cat((detached, raw_loss.detach().reshape(1), scaled.detach().reshape(1))),
        )

    def update(self):
        return self.detection_loss.update()

    def set_updates(self, updates: int):
        if hasattr(self.detection_loss, "set_updates"):
            return self.detection_loss.set_updates(updates)

    def state_dict(self):
        state = {"probe": {k: v.detach().cpu() for k, v in self.probe.state_dict().items()}}
        if hasattr(self.detection_loss, "state_dict"):
            state["detection_loss"] = self.detection_loss.state_dict()
        return state

    def load_state_dict(self, state):
        if not state:
            return
        if "probe" in state:
            self.probe.load_state_dict(state["probe"])
        if "detection_loss" in state and hasattr(self.detection_loss, "load_state_dict"):
            self.detection_loss.load_state_dict(state["detection_loss"])
