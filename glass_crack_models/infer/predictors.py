"""Model wrappers that turn RGB tiles into per-class score maps in [0, 1].

Track A (YOLO-seg): score = max over detections of (confidence x mask), per evaluated class.
Track B (smp): score = sigmoid probability.
Track C (RF-DETR) and Track D (Mask R-CNN): score = max over instances of (confidence x binary mask).
Evaluated classes: `linear_defect` always (for 4-class models: crack OR scratch), plus `crack` when the
model has a separate crack class, plus `pane` (linear defects OR broken_glass) when the model has the
plan V6 R2 `broken_glass` class. Only the curtain-wall pane metrics read `pane`.
"""
from __future__ import annotations

import json
import math
from contextlib import contextmanager
from pathlib import Path

import cv2
import numpy as np
import torch


PANE_CLASS = "broken_glass"


def eval_class_sources(class_names: list[str]) -> dict[str, list[int]]:
    idx = {n: i for i, n in enumerate(class_names)}
    if "linear_defect" in idx:
        return {"linear_defect": [idx["linear_defect"]]}
    if "crack" in idx:
        out = {"linear_defect": [idx[n] for n in ("crack", "scratch") if n in idx], "crack": [idx["crack"]]}
        if PANE_CLASS in idx:
            out["pane"] = out["linear_defect"] + [idx[PANE_CLASS]]
        return out
    raise ValueError(f"model classes {class_names} have neither linear_defect nor crack")


def default_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def torch_device(device: str | None) -> str:
    """Accept Ultralytics-style ids ('0', '0,1') as well as torch strings."""
    if not device:
        return default_device()
    return f"cuda:{device.split(',')[0]}" if device[0].isdigit() else device


class YoloPredictor:
    track = "A"

    def __init__(self, checkpoint: str | Path, device: str | None = None, conf: float = 0.01, max_det: int = 300):
        from ultralytics import YOLO
        self.checkpoint = str(checkpoint)
        self.model = YOLO(self.checkpoint)
        names = self.model.names
        self.class_names = [names[i] for i in sorted(names)]
        self.sources = eval_class_sources(self.class_names)
        self.eval_classes = list(self.sources)
        self.device = device or default_device()
        self.conf, self.max_det = conf, max_det

    def predict_batch(self, tiles: list[np.ndarray], imgsz: int | None = None) -> list[dict[str, np.ndarray]]:
        bgr = [cv2.cvtColor(t, cv2.COLOR_RGB2BGR) for t in tiles]
        if imgsz is None:
            imgsz = max(max(t.shape[:2]) for t in tiles)
        imgsz = int(np.ceil(imgsz / 32) * 32)
        results = self.model.predict(bgr, imgsz=imgsz, conf=self.conf, max_det=self.max_det, retina_masks=True,
                                     device=self.device, verbose=False)
        out = []
        for t, r in zip(tiles, results):
            h, w = t.shape[:2]
            maps = {c: np.zeros((h, w), np.float32) for c in self.eval_classes}
            if r.masks is not None and len(r.boxes):
                masks = r.masks.data.float().cpu().numpy()
                if masks.shape[1:] != (h, w):
                    masks = np.stack([cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR) for m in masks])
                conf = r.boxes.conf.cpu().numpy()
                cls = r.boxes.cls.cpu().numpy().astype(int)
                for name, ids in self.sources.items():
                    sel = np.isin(cls, ids)
                    if sel.any():
                        maps[name] = np.max(masks[sel] * conf[sel, None, None], axis=0).astype(np.float32)
            out.append(maps)
        return out


class SemsegPredictor:
    track = "B"

    def __init__(self, checkpoint: str | Path, device: str | None = None):
        from glass_crack_models.train.semseg_common import build_model
        self.checkpoint = str(checkpoint)
        ck = torch.load(self.checkpoint, map_location="cpu", weights_only=False)
        cfg = ck["config"]
        self.class_names = list(ck["classes"])
        self.model = build_model(cfg["arch"], cfg["encoder"], None, len(self.class_names))
        self.model.load_state_dict(ck["model"])
        self.device = torch_device(device)
        self.model.to(self.device).eval()
        self.sources = eval_class_sources(self.class_names)
        self.eval_classes = list(self.sources)

    @torch.no_grad()
    def predict_batch(self, tiles: list[np.ndarray]) -> list[dict[str, np.ndarray]]:
        from glass_crack_models.train.semseg_common import to_tensor
        h, w = tiles[0].shape[:2]
        ph, pw = int(np.ceil(h / 32) * 32), int(np.ceil(w / 32) * 32)
        x = torch.stack([to_tensor(t) for t in tiles]).to(self.device)
        if (ph, pw) != (h, w):
            x = torch.nn.functional.pad(x, (0, pw - w, 0, ph - h), mode="reflect")
        with torch.autocast(device_type="cuda", enabled=self.device.startswith("cuda")):
            prob = torch.sigmoid(self.model(x).float())[:, :, :h, :w].cpu().numpy()
        out = []
        for p in prob:
            out.append({name: np.max(p[ids], axis=0) for name, ids in self.sources.items()})
        return out


def score_maps_from_instances(
    height: int,
    width: int,
    masks: np.ndarray,
    confs: np.ndarray,
    class_ids: np.ndarray,
    class_names: list[str],
) -> dict[str, np.ndarray]:
    """Per evaluated class: max over instances of (confidence x mask)."""
    sources = eval_class_sources(class_names)
    maps = {c: np.zeros((height, width), np.float32) for c in sources}
    if masks.size == 0:
        return maps
    if masks.shape[-2:] != (height, width):
        masks = np.stack([cv2.resize(m.astype(np.float32), (width, height), interpolation=cv2.INTER_LINEAR) > 0.5
                          for m in masks])
    for name, ids in sources.items():
        sel = np.isin(class_ids, ids)
        if sel.any():
            maps[name] = np.max(masks[sel].astype(np.float32) * confs[sel, None, None], axis=0).astype(np.float32)
    return maps


def prefer_rfdetr_checkpoint(run_dir: Path) -> Path:
    for name in ("checkpoint_best_total.pth", "checkpoint_best_ema.pth", "checkpoint_best_regular.pth"):
        p = Path(run_dir) / name
        if p.exists():
            return p
    raise FileNotFoundError(f"no RF-DETR best checkpoint under {run_dir}")


def _experiment_track(checkpoint: Path) -> str | None:
    side = checkpoint.parent / "experiment.json"
    if side.exists():
        try:
            return json.loads(side.read_text()).get("track")
        except Exception:
            return None
    return None


@contextmanager
def rfdetr_mask_threshold(prob: float | None):
    """Binarize RF-DETR masks at sigmoid(logit) > prob instead of its fixed 0.5 (plan V7 P2).

    rfdetr 1.12 thresholds mask logits at 0 inside PostProcess._postprocess_masks; shifting the logits by
    logit(prob) before that call moves the cut without copying its code. prob None or 0.5 changes nothing."""
    if prob is None or abs(prob - 0.5) < 1e-9:
        yield
        return
    if not 0.0 < prob < 1.0:
        raise ValueError(f"mask threshold must be in (0, 1), got {prob}")
    from rfdetr.models.postprocess import PostProcess
    original = PostProcess.__dict__["_postprocess_masks"]
    fn = original.__func__ if isinstance(original, staticmethod) else original
    bias = math.log(prob / (1.0 - prob))

    def shifted(*args, **kwargs):
        if args and hasattr(args[0], "shape"):  # staticmethod: out_masks is the first argument
            args = (args[0] - bias, *args[1:])
        else:  # bound call on an instance: (self, out_masks, ...)
            args = (args[0], args[1] - bias, *args[2:])
        return fn(*args, **kwargs)

    PostProcess._postprocess_masks = staticmethod(shifted) if isinstance(original, staticmethod) else shifted
    try:
        yield
    finally:
        PostProcess._postprocess_masks = original


class RfDetrPredictor:
    track = "C"

    def __init__(self, checkpoint: str | Path, device: str | None = None, conf: float = 0.01,
                 mask_thr: float | None = None):
        from rfdetr import RFDETR
        self.checkpoint = str(checkpoint)
        self.device = torch_device(device)
        self.conf = conf
        self.mask_thr = mask_thr  # None = rfdetr's own 0.5 (plan V7 P2)
        # trust_checkpoint: local training artifacts we produced
        self.model = RFDETR.from_checkpoint(self.checkpoint, trust_checkpoint=True, device=self.device)
        # E16 checkpoints carry point_refiner.* weights, which rfdetr's loader drops (plan V7 R2)
        self.point_refine = False
        if Path(self.checkpoint).is_file():
            from glass_crack_models.train.rfdetr_point import install_from_checkpoint
            self.point_refine = install_from_checkpoint(self.model, self.checkpoint)
        names = getattr(self.model, "class_names", None) or getattr(self.model, "names", None)
        if names is None:
            raise RuntimeError(f"RF-DETR checkpoint missing class names: {self.checkpoint}")
        if isinstance(names, dict):
            # Sparse (e.g. COCO-style 1..N) ids: contiguous name list + id->index remap
            keys = sorted(names)
            self.class_names = [names[k] for k in keys]
            self._id_remap = {int(k): i for i, k in enumerate(keys)}
        else:
            self.class_names = list(names)
            self._id_remap = {i: i for i in range(len(self.class_names))}
        self.sources = eval_class_sources(self.class_names)
        self.eval_classes = list(self.sources)

    def predict_batch(self, tiles: list[np.ndarray]) -> list[dict[str, np.ndarray]]:
        out = []
        for tile in tiles:
            h, w = tile.shape[:2]
            with rfdetr_mask_threshold(self.mask_thr):
                det = self.model.predict(tile, threshold=self.conf)
            masks = getattr(det, "mask", None)
            if masks is None or len(masks) == 0:
                out.append({c: np.zeros((h, w), np.float32) for c in self.eval_classes})
                continue
            confs = np.asarray(det.confidence, dtype=np.float32)
            raw_ids = np.asarray(det.class_id, dtype=np.int64)
            # Unknown ids map to -1 so they match no evaluated class
            class_ids = np.array([self._id_remap.get(int(c), -1) for c in raw_ids], dtype=np.int64)
            out.append(score_maps_from_instances(h, w, np.asarray(masks), confs, class_ids, self.class_names))
        return out


class MaskRcnnPredictor:
    track = "D"

    def __init__(self, checkpoint: str | Path, device: str | None = None, conf: float = 0.01):
        from glass_crack_models.train.train_maskrcnn import build_model
        self.checkpoint = str(checkpoint)
        ck = torch.load(self.checkpoint, map_location="cpu", weights_only=False)
        self.class_names = list(ck["classes"])
        self.model = build_model(len(self.class_names), ck["config"]["mask_head"], coco=False)
        self.model.load_state_dict(ck["model"])
        self.model.roi_heads.score_thresh = conf  # keep low-confidence instances for the PR sweep
        self.device = torch_device(device)
        self.model.to(self.device).eval()
        self.sources = eval_class_sources(self.class_names)
        self.eval_classes = list(self.sources)

    @torch.no_grad()
    def predict_batch(self, tiles: list[np.ndarray]) -> list[dict[str, np.ndarray]]:
        from glass_crack_models.train.train_maskrcnn import to_tensor
        outs = self.model([to_tensor(t).to(self.device) for t in tiles])
        maps = []
        for t, o in zip(tiles, outs):
            h, w = t.shape[:2]
            masks = (o["masks"][:, 0] > 0.5).cpu().numpy()
            maps.append(score_maps_from_instances(h, w, masks, o["scores"].cpu().numpy(),
                                                  (o["labels"] - 1).cpu().numpy(), self.class_names))
        return maps


def load_predictor(checkpoint: str | Path, device: str | None = None, mask_thr: float | None = None):
    """mask_thr: RF-DETR only (plan V7 P2); any other track refuses it rather than silently ignoring it."""
    p = Path(checkpoint)
    # Track C first: RF-DETR checkpoints are also .pth, so check before the generic Track B route.
    track = _experiment_track(p)
    if track == "C" or (
        track is None and (p.name.lower().startswith("checkpoint_best_") or "rfdetr" in p.name.lower())
    ):
        return RfDetrPredictor(p, device, mask_thr=mask_thr)
    if mask_thr is not None:
        raise ValueError("--mask-thr is implemented for RF-DETR (Track C) checkpoints only")
    if track == "D":
        return MaskRcnnPredictor(p, device)
    if p.suffix == ".pth":
        return SemsegPredictor(p, device)
    return YoloPredictor(p, device)
