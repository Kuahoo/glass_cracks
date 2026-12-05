"""E16 (plan V7 R2): #6's point refinement (PointRend) on RF-DETR-Seg's mask head, without editing rfdetr.

RF-DETR-Seg predicts each query's mask as a dot product of the query with backbone features up-sampled to a
quarter of the input (126 x 126 at Large's 504 px). Those features come from a stride-12 ViT, so a thin crack is
a few blurry cells wide: the masks come out fatter than the labels (plan V7 P1). E12p showed that re-predicting the
most uncertain points from fine features fixes that on Mask R-CNN. Here:

- A small conv stem on the input image gives fine features at stride 2; the image itself is sampled too.
- `PointHead` (E12p's MLP, coarse logit fed into every layer) re-predicts a point from those fine features and the
  query's coarse logit there.
- Training: rfdetr's losses stay as they are; the final decoder layer adds `loss_mask_point_ce` / `_dice` at the
  same uncertainty-sampled points rfdetr uses for its own mask loss (3x oversampled, 75% most uncertain), on the
  matched queries, with rfdetr's mask loss weights.
- Inference: POINT_STEPS rounds of 2x bilinear up-sampling, each re-predicting the POINT_INFER most uncertain cells
  per query (126 -> 252 -> 504, the input size). rfdetr's PostProcess then resizes to the tile as before.

Hooked in by class swaps on the built LWDETR and SetCriterion (as E12p swaps torchvision's RoIHeads); the new
weights live under `point_refiner.*` in the checkpoint, which rfdetr's own loader ignores, so `install_from_checkpoint`
adds them back for inference.
"""
from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F  # noqa: N812

from glass_crack_models.train.train_maskrcnn import PointHead

POINT_STEPS = 2          # inference: mask head resolution x 4 (126 -> 504 for RF-DETR-Seg Large)
POINT_INFER = 4096       # cells re-predicted per query per step
STEM_CHANNELS = 64
PREFIX = "point_refiner."


class PointRefiner(nn.Module):
    """Fine features (conv stem at stride 2 + the image) and the point MLP."""

    def __init__(self, channels: int = STEM_CHANNELS):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, channels // 2, 3, stride=2, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(channels // 2, channels, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, 3, padding=1), nn.ReLU(inplace=True),
        )
        for m in self.stem:
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                nn.init.zeros_(m.bias)
        self.head = PointHead(channels + 3, 1)

    def point_logits(self, image: torch.Tensor, stem: torch.Tensor, coarse: torch.Tensor,
                     uv: torch.Tensor) -> torch.Tensor:
        """One image. image [3, H, W], stem [C, h, w], coarse logits [Q, hm, wm], uv [Q, P, 2] in [0, 1] (x, y)
        -> refined logits [Q, P]."""
        q, p = uv.shape[:2]
        fine = torch.cat([sample(stem[None], uv.reshape(1, -1, 2)), sample(image[None], uv.reshape(1, -1, 2))], 1)
        fine = fine[0].reshape(-1, q, p).permute(1, 0, 2)                      # [Q, C + 3, P]
        crs = sample(coarse[:, None], uv).to(fine.dtype)                       # [Q, 1, P]
        return self.head(fine, crs)[:, 0]

    def refine(self, image: torch.Tensor, coarse: torch.Tensor, steps: int = POINT_STEPS,
               n: int = POINT_INFER) -> torch.Tensor:
        """image [B, 3, H, W], coarse logits [B, Q, hm, wm] -> refined logits [B, Q, hm * 2**steps, same]."""
        stem = self.stem(image)
        logits = coarse
        for _ in range(steps):
            logits = F.interpolate(logits, scale_factor=2, mode="bilinear", align_corners=False)
            b, q, h, w = logits.shape
            k = min(n, h * w)
            flat = logits.reshape(b, q, h * w)
            idx = (-flat.abs()).topk(k, -1).indices                            # most uncertain cells
            uv = torch.stack([(idx % w).to(logits.dtype) + 0.5, (idx // w).to(logits.dtype) + 0.5], -1)
            uv = uv / torch.tensor([w, h], dtype=logits.dtype, device=logits.device)
            new = torch.stack([self.point_logits(image[i], stem[i], coarse[i], uv[i]) for i in range(b)])
            logits = flat.scatter(-1, idx, new.to(flat.dtype)).reshape(b, q, h, w)
        return logits


def sample(fmap: torch.Tensor, uv: torch.Tensor) -> torch.Tensor:
    """Bilinear sample. fmap [N, C, H, W], uv [N, P, 2] in [0, 1] (x, y) -> [N, C, P]."""
    return F.grid_sample(fmap, (uv[:, :, None] * 2 - 1).to(fmap.dtype), align_corners=False)[..., 0]


def install(model: nn.Module) -> nn.Module:
    """Give a built rfdetr LWDETR the point refiner (idempotent). Returns the model."""
    from rfdetr.models.lwdetr import LWDETR
    if getattr(model, "segmentation_head", None) is None:
        raise ValueError("point refinement needs an RF-DETR-Seg model")
    if not isinstance(model, PointRefineLWDETR):
        if type(model) is not LWDETR:
            raise TypeError(f"expected rfdetr's LWDETR, got {type(model).__name__}")
        model.__class__ = PointRefineLWDETR
        model.point_refiner = PointRefiner().to(next(model.parameters()).device)
    return model


def _lwdetr():
    from rfdetr.models.lwdetr import LWDETR
    return LWDETR


class PointRefineLWDETR(_lwdetr()):  # type: ignore[misc]
    """LWDETR whose final-layer masks are refined in eval mode; in training the final layer's sparse mask dict
    also carries the image, for PointRefineCriterion."""

    def forward(self, samples, targets=None, **kwargs):
        from rfdetr.utilities.tensors import nested_tensor_from_tensor_list
        if isinstance(samples, (list, torch.Tensor)):
            samples = nested_tensor_from_tensor_list(samples)
        out = super().forward(samples, targets, **kwargs)
        masks = out.get("pred_masks")
        if masks is None:
            return out
        if isinstance(masks, dict):          # training: rfdetr's sparse mask features
            masks["point_image"] = samples.tensors
        else:
            out["pred_masks"] = self.point_refiner.refine(samples.tensors, masks)
        return out


def _set_criterion():
    from rfdetr.models.criterion import SetCriterion
    return SetCriterion


class PointRefineCriterion(_set_criterion()):  # type: ignore[misc]
    """SetCriterion plus the point loss on the final layer (the only one whose mask dict carries `point_image`)."""

    def loss_masks(self, outputs, targets, indices, num_boxes):
        from rfdetr.models.criterion import _sample_target_masks_at_points, dice_loss, sigmoid_ce_loss
        from rfdetr.models.heads.segmentation import calculate_uncertainty, get_uncertain_point_coords_with_randomness
        losses = super().loss_masks(outputs, targets, indices, num_boxes)
        pm = outputs["pred_masks"]
        if not (isinstance(pm, dict) and "point_image" in pm):
            return losses
        refiner = self._point_refiner[0]
        image = pm["point_image"]
        idx = self._get_src_permutation_idx(indices)
        if idx[0].numel() == 0:
            zero = sum(p.sum() for p in refiner.parameters()) * 0.0
            return {**losses, "loss_mask_point_ce": zero, "loss_mask_point_dice": zero}
        # The matched queries' coarse logits, per image as rfdetr's loss_masks computes them (no per-match copy
        # of the feature map); rows stay in idx order, which _sample_target_masks_at_points expects.
        images = idx[0].unique().tolist()
        rows_of = {b: (idx[0] == b).nonzero()[:, 0] for b in images}
        coarse = torch.cat([torch.einsum("chw,nc->nhw", pm["spatial_features"][b], pm["query_features"][b, idx[1][r]])
                            for b, r in rows_of.items()]) + pm["bias"]
        coarse = coarse[torch.cat(list(rows_of.values())).argsort()]
        num_points = max(coarse.shape[-2], coarse.shape[-2] * coarse.shape[-1] // self.mask_point_sample_ratio)
        with torch.no_grad():
            uv = get_uncertain_point_coords_with_randomness(coarse[:, None].float(), calculate_uncertainty,
                                                            num_points, 3, 0.75)
            labels = _sample_target_masks_at_points(targets, indices, uv)
        stem = refiner.stem(image)
        logits = torch.empty(uv.shape[:2], device=uv.device, dtype=torch.float32)
        for b, rows in rows_of.items():
            logits[rows] = refiner.point_logits(image[b], stem[b], coarse[rows], uv[rows]).float()
        return {**losses,
                "loss_mask_point_ce": sigmoid_ce_loss(logits, labels, num_boxes),
                "loss_mask_point_dice": dice_loss(logits, labels, num_boxes)}


def install_criterion(criterion, model: nn.Module):
    """Swap a built SetCriterion to PointRefineCriterion, sharing `model`'s refiner, and weight the new losses
    like rfdetr's own mask losses."""
    if type(criterion) is not _set_criterion():
        raise TypeError(f"expected rfdetr's SetCriterion, got {type(criterion).__name__}")
    criterion.__class__ = PointRefineCriterion
    criterion._point_refiner = [model.point_refiner]   # a list, so it is not registered (and saved) twice
    w = criterion.weight_dict
    w["loss_mask_point_ce"], w["loss_mask_point_dice"] = w["loss_mask_ce"], w["loss_mask_dice"]
    return criterion


@contextmanager
def point_refine_training():
    """While active, rfdetr's training module builds its model and criterion with the point refiner."""
    from rfdetr.training import module_model
    build_model, build_criterion = module_model.build_model_from_config, module_model.build_criterion_from_config
    built: list[nn.Module] = []

    def model_fn(*args, **kwargs):
        built.append(install(build_model(*args, **kwargs)))
        return built[-1]

    def criterion_fn(*args, **kwargs):
        criterion, postprocess = build_criterion(*args, **kwargs)
        return install_criterion(criterion, built[-1]), postprocess

    module_model.build_model_from_config, module_model.build_criterion_from_config = model_fn, criterion_fn
    try:
        yield
    finally:
        module_model.build_model_from_config, module_model.build_criterion_from_config = build_model, build_criterion


def checkpoint_refiner_state(path: str | Path) -> dict[str, torch.Tensor] | None:
    """The `point_refiner.*` weights of an RF-DETR checkpoint (.pth or Lightning .ckpt), or None if it has none."""
    ck = torch.load(path, map_location="cpu", weights_only=False)  # our own training artifacts
    state = ck.get("model") or ck.get("state_dict") or ck if isinstance(ck, dict) else {}
    out = {}
    for k, v in state.items():
        key = k.removeprefix("model.").removeprefix("_orig_mod.")
        if key.startswith(PREFIX):
            out[key[len(PREFIX):]] = v
    return out or None


def install_from_checkpoint(rfdetr_model, path: str | Path) -> bool:
    """If the checkpoint has point-refiner weights, install the refiner on an rfdetr RFDETR wrapper's LWDETR and
    load them (rfdetr's own loader drops them as unexpected keys). Returns whether it did."""
    state = checkpoint_refiner_state(path)
    if state is None:
        return False
    net = install(rfdetr_model.model.model)
    net.point_refiner.load_state_dict(state)
    return True
