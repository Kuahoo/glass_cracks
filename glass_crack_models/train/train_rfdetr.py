"""Track C: RF-DETR-Seg training (E7) with resume and the run_eval hook.

    python -m glass_crack_models.train.train_rfdetr --config e7_rfdetr_seg.yaml [--seed 1]
    python -m glass_crack_models.train.train_rfdetr --config e7_rfdetr_seg.yaml --smoke    # laptop CPU check

Runs land in OUT_ROOT/runs/<exp_id>_s<seed>/ (RF-DETR's output_dir) with experiment.json (`track: C`).
RF-DETR reads a YOLO folder, not Ultralytics train lists, so the train split is materialized under
<run>/dataset/ from the same `weighting` list Track A uses (balanced: single-copy photos twice, augmented
pair copies once) plus valid; test is left out so training cannot touch it.
Re-running the same command resumes from last.ckpt, or only re-scores if training already finished.
When training ends, run_eval scores the preferred checkpoint (best_total, then ema, then regular).

Optional config keys (plan V5, Workstream 1; names as in train_yolo):
  data:               a data.yaml (``${DATA_ROOT}`` allowed) whose train/val folders replace `dataset` (proxy pretraining)
  subsample:          cap on train images, evenly spaced (CUBIT has 58,844 tiles)
  pretrain_weights:   checkpoint to start from instead of COCO (``${OUT_ROOT}/runs/E9pre_s0/checkpoint_best_total.pth``);
                      RF-DETR resizes the class head to the dataset's class count
  mask_head:          point_refine (plan V7 R2, E16): add #6's point refinement to the mask head (train/rfdetr_point.py)
  eval:               false to skip run_eval (pretraining runs, whose classes differ from the glass set)
  checkpoint_interval: epochs between 570 MB archive checkpoints (default: one, at the end); last.ckpt is kept every epoch
  labels:             glass-core label version (E8: v2 = audited copy); sets GLASS_LABELS for training and scoring
  extra_data:         list of {data: <data.yaml>, repeat: k, subsample: n} whose train images join the train split
                      (plan V6 R2). Their class names are appended after the glass names and their label ids shifted
                      to match, so classes 0-3 keep their ids. Valid stays glass only.
                      `negatives: true` (plan V7 F2) marks a set of crack-free images: its label files must all be
                      empty, and its names are not appended (it adds no class, only hard negatives).
"""
from __future__ import annotations

import json
import shutil
import zipfile
from collections import Counter
from contextlib import nullcontext
from pathlib import Path

import yaml

from glass_crack_models import paths
from glass_crack_models.data.relabel_classes import _link_or_copy
from glass_crack_models.infer.predictors import prefer_rfdetr_checkpoint, torch_device
from glass_crack_models.protocol import spread
from glass_crack_models.train.common import DATASETS, label_for, parser, setup, sources, train_images  # noqa: F401 (re-exported)

VARIANTS = {"nano": "RFDETRSegNano", "small": "RFDETRSegSmall", "medium": "RFDETRSegMedium", "large": "RFDETRSegLarge"}
BEST = ("checkpoint_best_total.pth", "checkpoint_best_ema.pth", "checkpoint_best_regular.pth")
SMOKE_TRAIN, SMOKE_VALID = 16, 8


def variant_class(name: str):
    import rfdetr
    key = name.lower().strip()
    if key not in VARIANTS:
        raise KeyError(f"unknown RF-DETR variant {name!r}; choose from {sorted(VARIANTS)}")
    return getattr(rfdetr, VARIANTS[key])


def mask_head_context(mask_head: str):
    """Context under which RFDETR.train builds the chosen mask head (stock: rfdetr's own)."""
    if mask_head == "stock":
        return nullcontext()
    if mask_head == "point_refine":
        from glass_crack_models.train.rfdetr_point import point_refine_training
        return point_refine_training()
    raise KeyError(f"unknown RF-DETR mask_head {mask_head!r}; choose stock or point_refine")


def shift_labels(text: str, offset: int) -> str:
    """YOLO label lines with every class id raised by `offset`."""
    if not offset:
        return text
    return "".join(f"{int(c) + offset} {rest}\n" for c, _, rest in (ln.partition(" ") for ln in text.splitlines()) if c)


def build_dataset(cfg: dict, out: Path, smoke: bool = False) -> Path:
    """YOLO folder for RF-DETR: <out>/{train,valid}/{images,labels} + data.yaml (hard links, copies as fallback)."""
    train, valid, names = sources(cfg)
    if cfg.get("subsample"):
        train = spread(train, int(cfg["subsample"]))
    if smoke:
        train, valid = spread(sorted(set(train)), SMOKE_TRAIN), spread(valid, SMOKE_VALID)
    train = [(img, 0) for img in train]
    for extra in cfg.get("extra_data") or []:
        imgs, _, extra_names = sources({"data": extra["data"]})
        if extra.get("subsample") or smoke:
            imgs = spread(imgs, SMOKE_TRAIN // 2 if smoke else int(extra["subsample"]))
        if extra.get("negatives"):
            labelled = [img.name for img in imgs if label_for(img).exists() and label_for(img).read_text().strip()]
            if labelled:
                raise ValueError(f"negatives set {extra['data']} has {len(labelled)} labelled images, e.g. {labelled[:3]}")
            train += [(img, 0) for img in imgs] * int(extra.get("repeat", 1))
            continue
        train += [(img, len(names)) for img in imgs] * int(extra.get("repeat", 1))
        names = names + extra_names
    shutil.rmtree(out, ignore_errors=True)
    for split, entries in (("train", train), ("valid", [(img, 0) for img in valid])):
        (out / split / "images").mkdir(parents=True)
        (out / split / "labels").mkdir(parents=True)
        seen = Counter()
        for img, offset in entries:
            k = seen[img.name]
            seen[img.name] += 1
            stem = img.stem + (f"_w{k}" if k else "")  # a repeat needs its own file name
            _link_or_copy(img, out / split / "images" / (stem + img.suffix))
            lbl = label_for(img)
            (out / split / "labels" / (stem + ".txt")).write_text(shift_labels(lbl.read_text(), offset) if lbl.exists() else "")
    (out / "data.yaml").write_text(yaml.safe_dump({"train": "train/images", "val": "valid/images",
                                                   "nc": len(names), "names": names}))
    print(f"dataset: {len(train)} train entries ({len(set(train))} images), {len(valid)} valid, classes {names} -> {out}")
    return out


def main(argv=None):
    args = parser(__doc__, f"1 epoch on {SMOKE_TRAIN} train / {SMOKE_VALID} valid images, batch 1; eval on 12 images"
                  ).parse_args(argv)
    run = setup(args)
    cfg, seed, name, run_dir = run.cfg, run.seed, run.name, run.dir
    variant = cfg.get("variant", "large")
    last, done = run_dir / "last.ckpt", run_dir / "train_done.json"
    if args.fresh:
        for f in (last, done, *(run_dir / b for b in BEST)):
            f.unlink(missing_ok=True)
    if last.exists() and not zipfile.is_zipfile(last):  # truncated write (disk full, killed job): start over
        last.replace(last.with_suffix(".ckpt.corrupt"))
        print(f"{name}: {last.name} is truncated; moved to {last.name}.corrupt and starting this run over")

    if done.exists():
        print(f"{name}: training already finished ({done})")
    else:
        epochs = int(cfg.get("epochs", 50))
        train_kw = dict(
            output_dir=str(run_dir), seed=seed, lr=float(cfg.get("lr", 1e-4)),
            epochs=epochs, batch_size=int(cfg.get("batch_size", 2)),
            grad_accum_steps=int(cfg.get("grad_accum_steps", 8)), num_workers=int(cfg.get("workers", 8)),
            checkpoint_interval=max(2, int(cfg.get("checkpoint_interval", epochs))),  # 1 would disable last.ckpt
        )
        if args.workers is not None:
            train_kw["num_workers"] = args.workers
        if args.smoke:
            train_kw.update(epochs=1, batch_size=1, grad_accum_steps=1, num_workers=0)
        if args.epochs:
            train_kw["epochs"] = args.epochs
        if args.device:
            train_kw["device"] = torch_device(args.device)
        if last.exists():  # same dataset folder as the interrupted run
            train_kw["resume"] = str(last)
            print(f"{name}: resuming from {last}")
        else:
            build_dataset(cfg, run_dir / "dataset", args.smoke)
            (run_dir / "experiment.json").write_text(json.dumps({**cfg, "track": "C"}, indent=1, default=str))
        model_kw = {"pretrain_weights": str(paths.resolve(cfg["pretrain_weights"]))} if cfg.get("pretrain_weights") else {}
        with mask_head_context(cfg.get("mask_head", "stock")):
            variant_class(variant)(**model_kw).train(dataset_dir=str(run_dir / "dataset"), **train_kw)
        done.write_text(json.dumps({"epochs": train_kw["epochs"], "checkpoint": prefer_rfdetr_checkpoint(run_dir).name}))

    run.evaluate(prefer_rfdetr_checkpoint(run_dir), f"rfdetr-seg-{variant}", pretrain="coco")


if __name__ == "__main__":
    main()
