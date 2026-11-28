"""Plumbing shared by every trainer: CLI, run setup, glass train lists, history log and the run_eval hook."""
from __future__ import annotations

import argparse
import csv
import os
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import yaml

from glass_crack_models import paths
from glass_crack_models.config import load_config
from glass_crack_models.data.rasterize import IMAGE_EXTS

DATASETS = {"linear": paths.linear_dir, "merged": paths.merged_dir}


def parser(doc: str, smoke_help: str) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--weighting", default=None, help="Override config: all | balanced | no_augpairs")
    ap.add_argument("--device", default=None)
    ap.add_argument("--smoke", action="store_true", help=smoke_help)
    ap.add_argument("--epochs", type=int, default=None, help="Override config (and the smoke default of 1)")
    ap.add_argument("--fresh", action="store_true", help="Ignore this run's checkpoints and start over")
    ap.add_argument("--no-eval", action="store_true")
    ap.add_argument("--workers", type=int, default=None, help="Override config dataloader workers")
    ap.add_argument("--compute-units", default="", help="Compute used, e.g. the cluster GPU (logged to results.csv)")
    return ap


@dataclass
class Run:
    args: argparse.Namespace
    cfg: dict
    seed: int
    name: str  # <exp_id>_s<seed>[_smoke]
    dir: Path  # OUT_ROOT/runs/<name>

    def evaluate(self, checkpoint: Path, task: str, pretrain: str = "", device: str | None = None):
        """Score `checkpoint` with run_eval unless --no-eval or `eval: false` (pretraining runs)."""
        if self.args.no_eval or self.cfg.get("eval") is False:
            return
        from glass_crack_models.eval import run_eval
        cfg, device = self.cfg, device or self.args.device
        ev = ["--checkpoint", str(checkpoint), "--exp-id", cfg["exp_id"], "--seed", str(self.seed), "--task", task,
              "--pretrain", cfg.get("pretrain", pretrain), "--weighting", cfg.get("weighting", ""),
              "--compute-units", self.args.compute_units, "--notes", cfg.get("notes", "")]
        if device:
            ev += ["--device", device]
        if self.args.smoke:
            ev += ["--limit", "12", "--bootstrap", "200", "--out", str(paths.out_root() / "evals" / self.name)]
        run_eval.main(ev)


def setup(args: argparse.Namespace) -> Run:
    """Config with CLI overrides applied, `labels:` exported as GLASS_LABELS, run folder created."""
    os.environ.setdefault("PYTHONHASHSEED", "0")
    cfg = load_config(args.config)
    if cfg.get("labels"):
        os.environ["GLASS_LABELS"] = str(cfg["labels"])
    if args.seed is not None:
        cfg["seed"] = args.seed
    if args.weighting:
        cfg["weighting"] = args.weighting
    seed = int(cfg.get("seed", 0))
    name = f"{cfg['exp_id']}_s{seed}" + ("_smoke" if args.smoke else "")
    run_dir = paths.out_root() / "runs" / name
    run_dir.mkdir(parents=True, exist_ok=True)
    return Run(args, cfg, seed, name, run_dir)


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def atomic_save(obj, path: Path):
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def append_history(path: Path, row: dict):
    new = not path.exists()
    with path.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)


# ---- glass train lists (Tracks C and D read YOLO folders directly) ----------------------------------

def train_images(src: Path, weighting: str) -> list[Path]:
    """Train images with repeats, exactly as Track A's data_<weighting>.yaml lists them."""
    if weighting == "all":
        return sorted((src / "train" / "images").iterdir())
    lst = src / f"train_{weighting}.txt"
    if not lst.exists():
        raise FileNotFoundError(f"{lst} missing: run `python -m glass_crack_models.data.relabel_classes` first")
    return [src / ln.removeprefix("./") for ln in lst.read_text().splitlines() if ln.strip()]


def label_for(img: Path) -> Path:
    """Ultralytics rule: the last /images/ becomes /labels/ (covers train/images/x.jpg and images/train/x.jpg)."""
    head, sep, tail = str(img).rpartition(f"{os.sep}images{os.sep}")
    return Path(head + f"{os.sep}labels{os.sep}" + tail if sep else str(img)).with_suffix(".txt")


def sources(cfg: dict) -> tuple[list[Path], list[Path], list[str]]:
    """Train entries (with repeats), valid images and class names, from `data:` or the glass `dataset`."""
    if "data" in cfg:
        y = paths.resolve(cfg["data"])
        d = yaml.safe_load(y.read_text())
        root = paths.resolve(d["path"]) if d.get("path") else y.parent
        folder = lambda k: sorted(p for p in (root / d[k]).iterdir() if p.suffix.lower() in IMAGE_EXTS)
        names = d["names"]
        return folder("train"), folder("val"), [names[k] for k in sorted(names)] if isinstance(names, dict) else list(names)
    src = DATASETS[cfg["dataset"]]()
    names = yaml.safe_load((src / "data_all.yaml").read_text())["names"]
    return train_images(src, cfg.get("weighting", "balanced")), sorted((src / "valid" / "images").iterdir()), list(names)
