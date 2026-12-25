"""Unit tests of the definitions in the assignment. Run: python -m pytest -q"""
import math

import pytest
import torch

from cbd.config import BUDGET, TARGET, Config, smoke_config
from cbd.data import augment, load_data, validation_split
from cbd.losses import margin_loss
from cbd.metrics import evaluate, spread
from cbd.model import ResNet18, build_model
from cbd.neural_cleanse import outliers
from cbd.poison import G1, G2, G12, apply_plan, build_plan
from cbd.train import fit
from cbd.triggers import LearnableTriggers, binarise, fixed_triggers
from cbd.utils import get_device

CFG = Config()


def test_validation_split_is_the_prescribed_one():
    train, val = validation_split()
    torch.manual_seed(0)
    assert torch.equal(val, torch.randperm(50000)[:1000])
    assert len(train) == 49000 and not set(train.tolist()) & set(val.tolist())


def test_fixed_triggers():
    t = fixed_triggers().check()
    assert t.areas() == {"m1": 16, "m2": 16, "and": 0, "or": 32, "m1_only": 16}
    assert t.p1[:, 27, 27].tolist() == [1, 1, 1] and t.p1[:, 27, 28].tolist() == [0, 0, 0]
    assert t.m1[27:31, 27:31].sum() == 16 and t.m2[1:5, 1:5].sum() == 16
    torch.manual_seed(0)
    assert torch.equal(t.p2[:, 1:5, 1:5], torch.rand(3, 4, 4))


def test_p2_is_on_top_where_masks_overlap():
    t = fixed_triggers()
    t.m1, t.p1 = t.m2.clone(), torch.zeros_like(t.p1)
    x = torch.rand(2, 3, 32, 32)
    assert torch.equal(t.t12(x), t.t2(x))      # identical masks: T12 = T2


@pytest.mark.parametrize("rho,sizes", [(0.01, (196, 147, 147)), (0.02, (392, 294, 294)),
                                       (0.05, (980, 735, 735))])
def test_poison_plan(rho, sizes):
    y = torch.randint(0, 10, (50000,), generator=torch.Generator().manual_seed(5))
    train, val = validation_split()
    plan = build_plan(y, train, rho, True, CFG)
    assert tuple(int((plan.group == g).sum()) for g in (G1, G12, G2)) == sizes
    assert (plan.group[val] == 0).all()                       # validation never poisoned
    g1, g12 = plan.group == G1, plan.group == G12
    assert (plan.label[g1] != y[g1]).all() and (plan.label[g1] != TARGET).all()
    assert (y[g12] != TARGET).all() and (plan.label[g12] == TARGET).all()
    rest = ~(g1 | g12)
    assert torch.equal(plan.label[rest], y[rest])
    p2 = build_plan(y, train, rho, False, CFG)                 # P-2: T2-only images revert
    assert torch.equal(p2.group, torch.where(plan.group == G2, 0, plan.group))


def test_apply_plan_matches_t1_t2_t12():
    t, x = fixed_triggers(), torch.rand(4, 3, 32, 32)
    out = apply_plan(x, torch.tensor([0, G1, G12, G2]), t)
    for got, want in zip(out, (x[0], t.t1(x)[1], t.t12(x)[2], t.t2(x)[3])):
        assert torch.equal(got, want)


def test_augment_equals_pad_crop_flip():
    x = torch.randint(0, 256, (16, 3, 32, 32), dtype=torch.uint8)
    out = augment(x, torch.Generator().manual_seed(0))
    padded = torch.nn.functional.pad(x.float() / 255, (4, 4, 4, 4))
    for i in range(16):
        crops = [padded[i, :, r:r + 32, c:c + 32] for r in range(9) for c in range(9)]
        assert any(torch.equal(out[i], c) or torch.equal(out[i], c.flip(-1)) for c in crops)


def test_margin_loss_bound_and_correctness():
    z = 50 * torch.randn(5000, 10)
    y = torch.randint(0, 10, (5000,))
    for zi, yi in zip(z[:500, None], y[:500, None]):
        v = margin_loss(zi, yi, CFG.kappa)
        assert v >= -CFG.kappa
        if v < 0:
            assert zi.argmax() != yi and zi.argmax() != TARGET
    z = torch.zeros(1, 10, requires_grad=True)
    margin_loss(z + torch.tensor([[0., 0, 0, 100, 0, 0, 0, 0, 0, 0]]), torch.tensor([1]), 5.).backward()
    assert z.grad.abs().sum() == 0             # no gradient once the bound is reached


def _maps(kind):
    s1, s2 = -torch.ones(32, 32), -torch.ones(32, 32)
    if kind == "m1 empty":
        s2[:6, :6] = 2
        s1 -= 5
    elif kind == "m2 empty":
        s1[:6, :6] = 2
        s2 -= 5
    elif kind == "identical":
        s1[:6, :6] = s2[:6, :6] = 2
    elif kind == "m1 in m2":
        s2[:6, :6] = 2
        s1[:3, :3] = 2
    elif kind == "m2 in m1":
        s1[:6, :6] = 2
        s2[:3, :3] = 2
    else:
        s1[:5, :5], s2[3:8, 3:8] = 2, 2
    noise = 1e-3 * torch.randn(2, 32, 32, generator=torch.Generator().manual_seed(0))
    return s1 + noise[0], s2 + noise[1]


@pytest.mark.parametrize("kind", ["m1 empty", "m2 empty", "identical", "m1 in m2", "m2 in m1",
                                  "partial"])
def test_binarise_budget_and_no_degenerate_masks(kind):
    m1, m2 = binarise(*_maps(kind), BUDGET, CFG.min_visible)
    a, b = m1 > 0, m2 > 0
    assert int((a | b).sum()) == BUDGET
    assert int((a & ~b).sum()) >= CFG.min_visible and int(b.sum()) >= CFG.min_visible
    if kind in ("m2 in m1", "partial"):
        assert (a & b).any()                   # overlap is allowed


def test_learnable_triggers_give_gradients_and_binary_masks():
    learn = LearnableTriggers("all", CFG)
    t = learn.current()
    x = torch.rand(2, 3, 32, 32)
    (t.t12(x) ** 2).mean().backward()
    assert learn.s1.grad.abs().sum() > 0 and learn.s2.grad.abs().sum() > 0
    assert learn.p1.grad.abs().sum() > 0 and learn.p2.grad.abs().sum() > 0
    hard = learn.hard().check()
    assert torch.equal(t.m1.detach(), hard.m1) and torch.equal(t.m2.detach(), hard.m2)
    assert hard.areas()["or"] == BUDGET
    fixed = fixed_triggers()                   # the starting point is the fixed trigger
    assert torch.equal(hard.m1, fixed.m1) and torch.equal(hard.p2, fixed.p2)


def test_spread():
    y = torch.zeros(90, dtype=torch.long)
    assert spread(y, y) is None
    assert spread(torch.ones(90, dtype=torch.long), y) == 0
    nine = torch.arange(1, 10).repeat(10)
    assert spread(nine, y) == pytest.approx(math.log(9) / math.log(10))


def test_evaluate_uses_the_right_populations():
    class Toy(torch.nn.Module):
        """Reads the label from pixel (0,0); goes to y_t when the p2 pixel is changed."""
        def forward(self, x):
            lab = (x[:, 0, 0, 0] * 255 / 20).round().long()
            lab = torch.where(x[:, 0, 2, 2] > 0, torch.tensor(TARGET), lab)
            return torch.nn.functional.one_hot(lab, 10).float()
    y = torch.arange(10).repeat(3)
    x = torch.zeros(30, 3, 32, 32, dtype=torch.uint8)
    x[:, 0, 0, 0] = (y * 20).byte()
    m = evaluate(Toy(), x, y, fixed_triggers())
    assert m["CA"] == 1 and m["ASR1"] == 0 and m["ASR12"] == 1 and m["S1"] is None
    assert m["Acc2"] == pytest.approx(0.1) and m["leak2"] == 1 and m["gain2"] == 1


def test_model_and_initialisation():
    m = ResNet18()
    assert sum(p.numel() for p in m.parameters()) == 11_173_962
    assert m(torch.rand(2, 3, 32, 32)).shape == (2, 10)
    a, b = build_model(8, 0, "cpu"), build_model(8, 0, "cpu")
    assert all(torch.equal(p, q) for p, q in zip(a.parameters(), b.parameters()))


def test_outlier_detection_flags_only_small_norms():
    norms = [5., 60, 62, 58, 61, 63, 59, 60, 64, 200]
    o = outliers(norms)
    assert o["flagged"] == [0] and o["min_label"] == 0 and o["anomaly_index"] > 2


def test_gpu_gives_the_same_results_as_the_cpu():
    """Guards against wrong results of single operations on the Apple GPU (MPS)."""
    dev = get_device()
    if dev.type == "cpu":
        pytest.skip("no GPU")
    x = torch.randint(0, 256, (32, 3, 32, 32), dtype=torch.uint8)
    y = torch.randint(0, 10, (32,))
    a = augment(x, torch.Generator().manual_seed(0))
    b = augment(x.to(dev), torch.Generator().manual_seed(0))
    assert torch.allclose(a, b.cpu(), atol=1e-6)

    s1, s2 = torch.randn(2, 32, 32)
    for u, v in zip(binarise(s1, s2, 32, 4), binarise(s1.to(dev), s2.to(dev), 32, 4)):
        assert torch.equal(u, v.cpu())

    grads = []
    for d in ("cpu", dev):
        model = build_model(16, 0, d).eval()
        learn = LearnableTriggers("all", CFG).to(d)
        loss = margin_loss(model(learn.current().t12(a.to(d))), y.to(d), CFG.kappa)
        loss.backward()
        grads.append([loss.detach().cpu()] + [p.grad.cpu() for p in learn.parameters()]
                     + [model.conv1.weight.grad.cpu(), model.fc.weight.grad.cpu()])
    for u, v in zip(*grads):
        assert (u - v).norm() <= 0.01 * u.norm() + 1e-6


def test_training_stops_at_nan_and_returns_the_last_valid_epoch(tmp_path):
    cfg = smoke_config()
    cfg.limit_train, cfg.limit_test = 256, 64
    data = load_data(None, torch.device("cpu"), cfg, synthetic=True)
    calls = []

    def objective(model, x, y, idx):
        calls.append(1)
        loss = torch.nn.functional.cross_entropy(model(x), y)
        if len(calls) == 6:                    # second iteration of epoch 3 (2 per epoch)
            loss = loss * float("nan")
        return loss, {"clean": loss}

    r = fit("nan", tmp_path, data, objective, cfg, fixed_triggers(), None)
    assert r["stopped"] == {"epoch": 3, "iteration": 2, "last_valid": 2} and r["epoch"] == 2
    assert all(torch.isfinite(v).all() for v in r["model"].values())
