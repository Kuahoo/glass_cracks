"""Track D: Mask R-CNN (torchvision R50-FPN v2), plan V6 step R1 — reproduction of literature #6.

    python -m glass_crack_models.train.train_maskrcnn --config e12a_maskrcnn.yaml [--seed 1]
    python -m glass_crack_models.train.train_maskrcnn --config e12_maskrcnn_iterup.yaml --smoke   # laptop CPU check

#6 (GlassCurtainCrackNet) is a two-stage instance segmenter: ResNet backbone, region proposals + RoIAlign,
and an iterative up-sampling mask head. E12a is the stock Mask R-CNN it compares against (28x28 masks);
E12 swaps in `mask_head: iterative_up` (28 -> 56 -> 112), a learned deconvolution stand-in. torchvision sizes
the mask targets from the predictor's output, so the head is the only change. E12p (`mask_head: point_refine`)
is the head as #6 describes it: 2x bilinear up-sampling, then a small fully connected network re-predicts the
most uncertain points from the mask and the backbone's P2 features (PointRend), 28 -> 56 -> 112 -> 224.
Backbone and schedule stay as in E12a, so E12a / E12 / E12p differ in the mask head only.

Same data as Track C: the glass `weighting` list (with repeats) for train, valid for checkpoint selection
(best valid Dice of the linear-defect union at score >= 0.5), test untouched. Runs land in
OUT_ROOT/runs/<exp_id>_s<seed>/ with experiment.json (`track: D`), last.pth (resume) and best.pth.
Re-running the same command resumes, or only re-scores if training already finished.

Config keys: mask_head (stock | iterative_up | point_refine), epochs, lr_steps, batch, lr, weight_decay, workers, coco (false: no
COCO init, e.g. offline smoke), plus `dataset`/`weighting`/`labels` as in train_rfdetr.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torchvision.models.detection.roi_heads import RoIHeads, fastrcnn_loss, maskrcnn_loss

from glass_crack_models.data.rasterize import polygon_to_mask, read_yolo, semantic_mask
from glass_crack_models.infer.predictors import eval_class_sources, torch_device
from glass_crack_models.protocol import spread
from glass_crack_models.train.common import append_history, atomic_save, label_for, parser, seed_everything, setup, sources
from glass_crack_models.viz.overlay import read_rgb

SMOKE_TRAIN, SMOKE_VALID = 8, 4
IMGSZ = 640


class IterativeUpMaskPredictor(nn.Module):
    """Mask predictor that up-samples the 14x14 RoI features in `stages` + 1 steps of 2x (#6's iterative head).
    Channels halve after the first step to keep the 112x112 maps affordable."""

    def __init__(self, in_channels: int, num_classes: int, stages: int = 2):
        super().__init__()
        layers, c = [nn.ConvTranspose2d(in_channels, in_channels, 2, 2), nn.ReLU(inplace=True)], in_channels
        for _ in range(stages):
            layers += [nn.ConvTranspose2d(c, c // 2, 2, 2), nn.ReLU(inplace=True),
                       nn.Conv2d(c // 2, c // 2, 3, padding=1), nn.ReLU(inplace=True)]
            c //= 2
        self.up = nn.Sequential(*layers)
        self.logits = nn.Conv2d(c, num_classes, 1)
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                nn.init.zeros_(m.bias)

    def forward(self, x):
        return self.logits(self.up(x))


# E12p: #6's head as the paper describes it (Fig. 5): up-sample the coarse mask 2x bilinearly, pick points, and
# re-predict each point with a small fully connected network from the up-sampled mask and backbone features.
# This is PointRend (Kirillov et al., CVPR 2020); its Mask R-CNN settings are used where #6 gives none.
POINT_TRAIN = 14 * 14        # points per RoI in training
POINT_OVERSAMPLE = 3         # draw 3x random points, keep the most uncertain ...
POINT_IMPORTANCE = 0.75      # ... 75% of them, the rest uniform
POINT_STEPS = 3              # inference: 28 -> 56 -> 112 -> 224
POINT_INFER = 28 * 28        # points re-predicted per step
FINE_LEVEL, FINE_STRIDE = "0", 4   # FPN P2: the finest backbone features


class PointHead(nn.Module):
    """Per-point MLP (1x1 Conv1d): fine features + the coarse class logits at the point, which are fed again
    into every layer (PointRend). in: fine [R, C, N], coarse [R, K, N]; out: logits [R, K, N]."""

    def __init__(self, in_channels: int, num_classes: int, hidden: int = 256, layers: int = 3):
        super().__init__()
        self.fcs, c = nn.ModuleList(), in_channels + num_classes
        for _ in range(layers):
            self.fcs.append(nn.Conv1d(c, hidden, 1))
            c = hidden + num_classes
        self.out = nn.Conv1d(c, num_classes, 1)
        for fc in self.fcs:
            nn.init.kaiming_normal_(fc.weight, mode="fan_out", nonlinearity="relu")
            nn.init.zeros_(fc.bias)
        nn.init.normal_(self.out.weight, std=0.001)
        nn.init.zeros_(self.out.bias)

    def forward(self, fine, coarse):
        x = fine
        for fc in self.fcs:
            x = nn.functional.relu(fc(torch.cat([x, coarse], 1)))
        return self.out(torch.cat([x, coarse], 1))


def sample_coarse(logits: torch.Tensor, uv: torch.Tensor) -> torch.Tensor:
    """logits [R, K, S, S] over each box; uv [R, N, 2] in box coordinates [0, 1] -> [R, K, N] (bilinear)."""
    out = nn.functional.grid_sample(logits, uv[:, :, None] * 2 - 1, align_corners=False)
    return out[..., 0]


def box_to_image(boxes: torch.Tensor, uv: torch.Tensor) -> torch.Tensor:
    """boxes [R, 4] (x0, y0, x1, y1), uv [R, N, 2] -> image coordinates [R, N, 2]."""
    return boxes[:, None, :2] + uv * (boxes[:, None, 2:] - boxes[:, None, :2])


def sample_fine(fmap: torch.Tensor, boxes: list[torch.Tensor], uv: torch.Tensor) -> torch.Tensor:
    """Backbone features at box points. fmap [B, C, h, w] at FINE_STRIDE; boxes per image; uv [sum R, N, 2]
    -> [sum R, C, N] (bilinear, so a point between feature cells mixes them)."""
    out, start = [], 0
    h, w = fmap.shape[-2:]
    for i, b in enumerate(boxes):
        r = len(b)
        if not r:
            continue
        xy = box_to_image(b, uv[start:start + r])
        grid = torch.stack([xy[..., 0] / (FINE_STRIDE * w), xy[..., 1] / (FINE_STRIDE * h)], -1) * 2 - 1
        f = nn.functional.grid_sample(fmap[i:i + 1], grid.reshape(1, -1, 1, 2).to(fmap.dtype), align_corners=False)
        out.append(f[0, :, :, 0].reshape(fmap.shape[1], r, -1).permute(1, 0, 2))
        start += r
    return torch.cat(out) if out else fmap.new_zeros((0, fmap.shape[1], uv.shape[1]))


def uncertain_cells(logits: torch.Tensor, n: int) -> tuple[torch.Tensor, torch.Tensor]:
    """logits [R, 1, S, S] -> (flat indices [R, n], uv centres [R, n, 2]) of the n cells closest to 0."""
    s = logits.shape[-1]
    idx = (-logits.reshape(len(logits), -1).abs()).topk(min(n, s * s), 1).indices
    uv = torch.stack([(idx % s).to(logits.dtype) + 0.5, (idx // s).to(logits.dtype) + 0.5], -1) / s
    return idx, uv


class PointRefineRoIHeads(RoIHeads):
    """torchvision RoIHeads whose mask branch adds #6's point refinement on top of the stock 28x28 coarse head.

    Training: the usual mask loss on the coarse 28x28 logits, plus `loss_mask_point`, a BCE at POINT_TRAIN points
    per positive RoI (mostly the coarse mask's most uncertain points), against the full-resolution GT mask.
    Inference: POINT_STEPS rounds of 2x bilinear up-sampling, each re-predicting the POINT_INFER most uncertain
    cells, so masks come out 224x224 per box. Boxes and classes are the stock RoIHeads code."""

    def forward(self, features, proposals, image_shapes, targets=None):
        if self.training:
            proposals, matched_idxs, labels, regression_targets = self.select_training_samples(proposals, targets)
        box_features = self.box_head(self.box_roi_pool(features, proposals, image_shapes))
        class_logits, box_regression = self.box_predictor(box_features)
        if self.training:
            loss_cls, loss_box = fastrcnn_loss(class_logits, box_regression, labels, regression_targets)
            pos = [torch.where(lab > 0)[0] for lab in labels]
            boxes = [p[i] for p, i in zip(proposals, pos)]
            matched = [m[i] for m, i in zip(matched_idxs, pos)]
            gt_masks, gt_labels = [t["masks"] for t in targets], [t["labels"] for t in targets]
            coarse = self.coarse_logits(features, boxes, image_shapes)
            return [], {"loss_classifier": loss_cls, "loss_box_reg": loss_box,
                        "loss_mask": maskrcnn_loss(coarse, boxes, gt_masks, gt_labels, matched),
                        "loss_mask_point": self.point_loss(features, coarse, boxes, gt_masks, gt_labels, matched)}
        boxes, scores, labels = self.postprocess_detections(class_logits, box_regression, proposals, image_shapes)
        coarse = self.coarse_logits(features, boxes, image_shapes)
        probs = self.refine(features, coarse, boxes, torch.cat(labels)).sigmoid().split([len(b) for b in boxes])
        return [{"boxes": b, "labels": lab, "scores": s, "masks": m}
                for b, lab, s, m in zip(boxes, labels, scores, probs)], {}

    def coarse_logits(self, features, boxes, image_shapes):
        return self.mask_predictor(self.mask_head(self.mask_roi_pool(features, boxes, image_shapes)))

    def point_logits(self, features, coarse, boxes, uv, labels):
        """The point head's logit for each RoI's own class at uv -> [R, N]."""
        fine = sample_fine(features[FINE_LEVEL], boxes, uv)
        out = self.point_head(fine, sample_coarse(coarse, uv).to(fine.dtype))
        return out[torch.arange(len(labels), device=out.device), labels]

    def point_loss(self, features, coarse, boxes, gt_masks, gt_labels, matched):
        r = len(coarse)
        if not r:
            return coarse.sum() * 0
        labels = torch.cat([lab[m] for lab, m in zip(gt_labels, matched)])
        rows = torch.arange(r, device=coarse.device)
        with torch.no_grad():   # PointRend point selection: oversample, keep the most uncertain, add uniform
            cand = torch.rand(r, POINT_OVERSAMPLE * POINT_TRAIN, 2, device=coarse.device)
            unc = -sample_coarse(coarse.float(), cand)[rows, labels].abs()
            k = int(POINT_IMPORTANCE * POINT_TRAIN)
            top = unc.topk(k, 1).indices
            uv = torch.cat([cand.gather(1, top[..., None].expand(-1, -1, 2)),
                            torch.rand(r, POINT_TRAIN - k, 2, device=coarse.device)], 1)
            target, start = [], 0
            for b, gm, m in zip(boxes, gt_masks, matched):
                n = len(b)
                if not n:
                    continue
                xy = box_to_image(b, uv[start:start + n])
                hh, ww = gm.shape[-2:]
                x = xy[..., 0].floor().long().clamp(0, ww - 1)
                y = xy[..., 1].floor().long().clamp(0, hh - 1)
                target.append(gm[m[:, None].expand_as(x), y, x].float())
                start += n
            target = torch.cat(target)
        logits = self.point_logits(features, coarse, boxes, uv, labels)
        return nn.functional.binary_cross_entropy_with_logits(logits.float(), target)

    def refine(self, features, coarse, boxes, labels):
        """Coarse [R, K, 28, 28] -> refined logits of each RoI's class [R, 1, 28 * 2**POINT_STEPS, same]."""
        logits = coarse[torch.arange(len(labels), device=coarse.device), labels][:, None]
        for _ in range(POINT_STEPS):
            logits = nn.functional.interpolate(logits, scale_factor=2, mode="bilinear", align_corners=False)
            if not len(labels):
                continue
            s = logits.shape[-1]
            idx, uv = uncertain_cells(logits, POINT_INFER)
            flat = logits.reshape(len(labels), -1).scatter(
                1, idx, self.point_logits(features, coarse, boxes, uv, labels).to(logits.dtype))
            logits = flat.reshape(len(labels), 1, s, s)
        return logits


MASK_HEADS = ("stock", "iterative_up", "point_refine")


def build_model(num_classes: int, mask_head: str = "stock", coco: bool = True):
    """`num_classes` excludes background. COCO-initialised, with fresh box and mask predictors."""
    from torchvision.models.detection import MaskRCNN_ResNet50_FPN_V2_Weights, maskrcnn_resnet50_fpn_v2
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
    from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor
    model = maskrcnn_resnet50_fpn_v2(weights=MaskRCNN_ResNet50_FPN_V2_Weights.COCO_V1 if coco else None,
                                     weights_backbone=None, min_size=IMGSZ, max_size=IMGSZ)
    n = num_classes + 1
    model.roi_heads.box_predictor = FastRCNNPredictor(model.roi_heads.box_predictor.cls_score.in_features, n)
    if mask_head in ("stock", "point_refine"):
        model.roi_heads.mask_predictor = MaskRCNNPredictor(256, 256, n)
    elif mask_head == "iterative_up":
        model.roi_heads.mask_predictor = IterativeUpMaskPredictor(256, n)
    else:
        raise ValueError(f"unknown mask_head {mask_head!r}; one of {MASK_HEADS}")
    if mask_head == "point_refine":
        # Keep every COCO-initialised RoIHeads part; only the mask branch's forward changes, plus the point MLP.
        model.roi_heads.__class__ = PointRefineRoIHeads
        model.roi_heads.point_head = PointHead(model.backbone.out_channels, n)
    return model


def build_augment():
    """Same pixel/geometry recipe as Track B (flips, rot90, mild colour)."""
    import albumentations as A
    return A.Compose([A.HorizontalFlip(p=0.5), A.VerticalFlip(p=0.5), A.RandomRotate90(p=0.5),
                      A.RandomBrightnessContrast(0.1, 0.1, p=0.3)])


def to_tensor(img: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).float() / 255.0


def make_target(masks: list[np.ndarray], labels: list[int]) -> dict:
    """torchvision target from instance masks; empty or vanished masks are dropped, labels shift by 1 (0 = background)."""
    keep = [(m, c) for m, c in zip(masks, labels) if m.any()]
    if not keep:
        return {"boxes": torch.zeros((0, 4)), "labels": torch.zeros((0,), dtype=torch.int64),
                "masks": torch.zeros((0, IMGSZ, IMGSZ), dtype=torch.uint8)}
    boxes = []
    for m, _ in keep:
        ys, xs = np.nonzero(m)
        boxes.append([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1])
    return {"boxes": torch.tensor(boxes, dtype=torch.float32),
            "labels": torch.tensor([c + 1 for _, c in keep], dtype=torch.int64),
            "masks": torch.from_numpy(np.stack([m for m, _ in keep]).astype(np.uint8))}


class InstanceDataset(torch.utils.data.Dataset):
    def __init__(self, images: list[Path], augment=None):
        self.images, self.augment = images, augment

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        img = read_rgb(self.images[i])
        if img.shape[:2] != (IMGSZ, IMGSZ):
            img = cv2.resize(img, (IMGSZ, IMGSZ), interpolation=cv2.INTER_AREA)
        inst = read_yolo(label_for(self.images[i]))
        masks = [polygon_to_mask(p, IMGSZ, IMGSZ).astype(np.uint8) for _, p in inst]
        labels = [c for c, _ in inst]
        if self.augment is not None:
            out = self.augment(image=img, masks=masks) if masks else self.augment(image=img)
            img, masks = out["image"], list(out.get("masks", masks))
        return to_tensor(img), make_target([np.asarray(m, bool) for m in masks], labels)


def collate(batch):
    return tuple(zip(*batch))


@torch.no_grad()
def valid_dice(model, images: list[Path], linear_ids: list[int], device: str) -> float:
    """Dice of the linear-defect union (instances with score >= 0.5, mask > 0.5) over all valid pixels."""
    model.eval()
    inter = total = 0
    for p in images:
        img = read_rgb(p)
        h, w = img.shape[:2]
        out = model([to_tensor(img).to(device)])[0]
        sel = (out["scores"] >= 0.5) & torch.isin(out["labels"] - 1, torch.tensor(linear_ids, device=device))
        pm = (out["masks"][sel, 0] > 0.5).any(0).cpu().numpy() if sel.any() else np.zeros((h, w), bool)
        gm = semantic_mask(read_yolo(label_for(p)), h, w, set(linear_ids)).astype(bool)
        inter += int((pm & gm).sum())
        total += int(pm.sum() + gm.sum())
    return 2 * inter / total if total else 0.0


def main(argv=None):
    args = parser(__doc__, f"1 epoch on {SMOKE_TRAIN} train / {SMOKE_VALID} valid images, batch 2; eval on 12 images"
                  ).parse_args(argv)
    run = setup(args)
    cfg, seed, name, run_dir = run.cfg, run.seed, run.name, run.dir
    seed_everything(seed)
    device = torch_device(args.device)
    amp = bool(cfg.get("amp", True)) and device.startswith("cuda")
    last_p, best_p, hist_p, done = (run_dir / f for f in ("last.pth", "best.pth", "history.csv", "train_done.json"))

    train, valid, names = sources(cfg)
    epochs, batch = int(cfg.get("epochs", 26)), int(cfg.get("batch", 4))
    workers = args.workers if args.workers is not None else int(cfg.get("workers", 4))
    lr_steps = [int(s) for s in cfg.get("lr_steps", [16, 22])]
    if args.smoke:
        train, valid = spread(sorted(set(train)), SMOKE_TRAIN), spread(valid, SMOKE_VALID)
        epochs, batch, workers, lr_steps = 1, 2, 0, []
    if args.epochs:
        epochs = args.epochs
    head = cfg.get("mask_head", "stock")
    linear_ids = eval_class_sources(names)["linear_defect"]
    model_cfg = {"mask_head": head, "classes": names}

    if done.exists() and not args.fresh:
        print(f"{name}: training already finished ({done})")
    else:
        model = build_model(len(names), head, coco=bool(cfg.get("coco", True))).to(device)
        g = torch.Generator().manual_seed(seed)
        dl = torch.utils.data.DataLoader(InstanceDataset(train, build_augment()), batch_size=batch, shuffle=True,
                                         generator=g, num_workers=workers, collate_fn=collate, drop_last=True,
                                         persistent_workers=workers > 0, pin_memory=device.startswith("cuda"))
        params = [p for p in model.parameters() if p.requires_grad]
        # torchvision reference: lr 0.02 at batch 16, scaled linearly; 1-epoch linear warmup.
        opt = torch.optim.SGD(params, lr=float(cfg.get("lr", 0.02 * batch / 16)), momentum=0.9,
                              weight_decay=float(cfg.get("weight_decay", 1e-4)))
        sched = torch.optim.lr_scheduler.MultiStepLR(opt, lr_steps, gamma=0.1)
        scaler = torch.amp.GradScaler("cuda", enabled=amp)
        start, best = 0, -1.0
        if last_p.exists() and not args.fresh:
            st = torch.load(last_p, map_location="cpu", weights_only=False)
            model.load_state_dict(st["model"])
            opt.load_state_dict(st["optimizer"])
            sched.load_state_dict(st["scheduler"])
            scaler.load_state_dict(st["scaler"])
            start, best = st["epoch"] + 1, st["best"]
            print(f"{name}: resumed at epoch {start} (best valid Dice {best:.4f})")
        else:
            (run_dir / "experiment.json").write_text(json.dumps({**cfg, "track": "D"}, indent=1, default=str))
        warm = len(dl)
        for epoch in range(start, epochs):
            model.train()
            t0, losses = time.time(), []
            for it, (x, y) in enumerate(dl):
                if epoch == 0 and it < warm:
                    for pg in opt.param_groups:
                        pg["lr"] = pg["initial_lr"] * (0.001 + 0.999 * it / warm)
                x = [t.to(device, non_blocking=True) for t in x]
                y = [{k: v.to(device, non_blocking=True) for k, v in t.items()} for t in y]
                with torch.autocast(device_type="cuda", enabled=amp):
                    loss = sum(model(x, y).values())
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                losses.append(loss.item())
            lr = opt.param_groups[0]["lr"]
            sched.step()
            dice = valid_dice(model, valid, linear_ids, device)
            improved = dice > best
            best = max(best, dice)
            if improved:
                atomic_save({"model": model.state_dict(), "config": model_cfg, "classes": names, "epoch": epoch,
                             "val_dice": dice, "experiment": cfg}, best_p)
            atomic_save({"model": model.state_dict(), "optimizer": opt.state_dict(), "scheduler": sched.state_dict(),
                         "scaler": scaler.state_dict(), "epoch": epoch, "best": best}, last_p)
            row = {"epoch": epoch, "train_loss": round(float(np.mean(losses)), 5), "val_dice": round(dice, 5),
                   "lr": lr, "seconds": round(time.time() - t0, 1)}
            append_history(hist_p, row)
            print(f"epoch {epoch + 1}/{epochs} loss {row['train_loss']:.4f} val_dice {dice:.4f}"
                  f"{' *' if improved else ''} ({row['seconds']}s)", flush=True)
        done.write_text(json.dumps({"epochs": epochs, "best_val_dice": best}))

    run.evaluate(best_p, f"maskrcnn-r50fpnv2-{head}", pretrain="coco", device=device)


if __name__ == "__main__":
    main()
