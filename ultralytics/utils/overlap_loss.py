"""Overlap-target construction and auxiliary loss for the train17 pilot."""
import torch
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
