"""E16 point refinement on RF-DETR-Seg (plan V7 R2): loss wiring, eval shapes, checkpoint round trip. CPU, no
downloads (RF-DETR-Seg Nano at random init). Skipped where rfdetr is not installed."""
import dataclasses

import pytest
import torch

pytest.importorskip("rfdetr")
pytest.importorskip("pytorch_lightning")

from rfdetr.config import RFDETRSegNanoConfig, SegmentationTrainConfig  # noqa: E402
from rfdetr.models._defaults import MODEL_DEFAULTS  # noqa: E402
from rfdetr.training import module_model  # noqa: E402

from glass_crack_models.train import rfdetr_point as rp  # noqa: E402


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    torch.manual_seed(0)
    mc = RFDETRSegNanoConfig(pretrain_weights=None, num_classes=5)
    tc = SegmentationTrainConfig(dataset_dir=str(tmp_path_factory.mktemp("d")), output_dir=str(tmp_path_factory.mktemp("o")))
    defaults = dataclasses.replace(MODEL_DEFAULTS, force_no_pretrain=True)
    with rp.point_refine_training():
        model = module_model.build_model_from_config(mc, tc, defaults=defaults)
        criterion, _ = module_model.build_criterion_from_config(mc, tc)
    return model, criterion, mc


def targets(n_img: int, size: int):
    out = []
    for i in range(n_img):
        m = torch.zeros(2, size, size, dtype=torch.bool)
        m[0, 40:44, 20:200] = True           # a thin "crack"
        m[1, 100:180, 100:180] = True        # a pane
        out.append({"labels": torch.tensor([0, 4]), "masks": m,
                    "boxes": torch.tensor([[0.35, 0.135, 0.58, 0.02], [0.45, 0.45, 0.26, 0.26]])})
    return out


def test_context_restores_builders(built):
    from rfdetr.models import lwdetr
    assert module_model.build_model_from_config is lwdetr.build_model_from_config
    assert module_model.build_criterion_from_config is lwdetr.build_criterion_from_config


def test_install_swaps_classes(built):
    model, criterion, _ = built
    assert isinstance(model, rp.PointRefineLWDETR) and hasattr(model, "point_refiner")
    assert isinstance(criterion, rp.PointRefineCriterion)
    assert criterion._point_refiner[0] is model.point_refiner
    assert {"loss_mask_point_ce", "loss_mask_point_dice"} <= set(criterion.weight_dict)
    assert not any(k.startswith("point_refiner") for k in criterion.state_dict())


def test_train_loss_reaches_refiner(built):
    model, criterion, mc = built
    model.train(); criterion.train()
    size = mc.resolution
    out = model(torch.randn(2, 3, size, size))
    assert "point_image" in out["pred_masks"]
    assert all("point_image" not in a["pred_masks"] for a in out["aux_outputs"])
    losses = criterion(out, targets(2, size))
    for k in ("loss_mask_point_ce", "loss_mask_point_dice"):
        assert k in losses and torch.isfinite(losses[k])
    assert not any(k.startswith("loss_mask_point") and k[-1].isdigit() for k in losses)  # final layer only
    w = criterion.weight_dict
    sum(v * w[k] for k, v in losses.items() if k in w).backward()
    grads = [p.grad for p in model.point_refiner.parameters()]
    assert all(g is not None for g in grads) and any(g.abs().sum() > 0 for g in grads)
    model.zero_grad()


def test_eval_masks_are_refined(built):
    model, _, mc = built
    model.eval()
    size = mc.resolution
    with torch.no_grad():
        out = model(torch.randn(1, 3, size, size))
    q = mc.num_queries
    assert out["pred_masks"].shape == (1, q, size // 4 * 2 ** rp.POINT_STEPS, size // 4 * 2 ** rp.POINT_STEPS)
    assert torch.isfinite(out["pred_masks"]).all()


def test_refine_only_touches_uncertain_cells():
    torch.manual_seed(0)
    r = rp.PointRefiner().eval()
    coarse = torch.full((1, 2, 8, 8), 8.0)
    coarse[0, 0, 3:5] = 0.1                  # an uncertain band
    with torch.no_grad():
        out = r.refine(torch.randn(1, 3, 32, 32), coarse, steps=1, n=32)
    up = torch.nn.functional.interpolate(coarse, scale_factor=2, mode="bilinear", align_corners=False)
    changed = (out != up)
    assert changed.sum() <= 2 * 32 and changed[0, 0].sum() > 0
    assert not changed[0, 0, :4].any()       # confident cells far from the band are kept


def test_checkpoint_round_trip(built, tmp_path):
    model, _, _ = built
    path = tmp_path / "checkpoint_best_total.pth"
    torch.save({"model": model.state_dict(), "args": None}, path)
    state = rp.checkpoint_refiner_state(path)
    assert state is not None and set(state) == set(model.point_refiner.state_dict())
    lightning = tmp_path / "last.ckpt"
    torch.save({"state_dict": {"model." + k: v for k, v in model.state_dict().items()}}, lightning)
    assert set(rp.checkpoint_refiner_state(lightning)) == set(state)
    plain = tmp_path / "e13.pth"
    torch.save({"model": {k: v for k, v in model.state_dict().items() if not k.startswith("point_refiner")}}, plain)
    assert rp.checkpoint_refiner_state(plain) is None
