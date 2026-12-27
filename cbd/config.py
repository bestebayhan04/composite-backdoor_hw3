"""All constants, hyper-parameters and the list of experiments (Table 2)."""
from dataclasses import dataclass, asdict
from typing import Optional, Tuple

NUM_CLASSES = 10
TARGET = 0                       # y_t = airplane
BUDGET = 32                      # B, maximum |m1 v m2|
CLASSES = ("airplane", "automobile", "bird", "cat", "deer",
           "dog", "frog", "horse", "ship", "truck")
MEAN = (0.4914, 0.4822, 0.4465)
STD = (0.2470, 0.2435, 0.2616)


@dataclass
class Config:
    """Hyper-parameters. The first block is prescribed by the assignment."""

    # --- common setup (prescribed) ---
    epochs: int = 30
    batch_size: int = 128
    lr: float = 0.1
    momentum: float = 0.9
    weight_decay: float = 5e-4
    milestones: Tuple[int, ...] = (15, 25)
    seed: int = 0

    # --- data poisoning (Part A): shares of the poisoning budget ---
    share_t12: float = 0.30       # group G12, label y_t
    share_t2: float = 0.30        # group G2, true label (cover samples)
    #                               group G1 (T1, random wrong label) gets the rest

    # --- training control (Part B) ---
    trig_fraction: float = 0.25   # triggered copies per behaviour / batch size
    kappa: float = 5.0            # margin of the bounded untargeted loss (logits)
    w_t1: float = 1.0
    w_t12: float = 1.0
    w_t2: float = 1.0

    # --- learnable triggers (Parts C and D) ---
    patch_lr: float = 0.01        # Adam step size for p1, p2 in [0, 1]
    score_lr: float = 0.02        # Adam step size for the mask scores s1, s2
    mask_tau: float = 1.0         # temperature of the straight-through sigmoid
    min_visible: int = 4          # minimum |m1 \ m2| and |m2| (no degenerate masks)
    freeze_epoch: int = 20        # trigger is constant after this epoch

    # --- surrogate (data-poisoning versions of Parts C and D) ---
    pool_size: int = 10_000
    sim_restarts: int = 10        # copies restarted from the surrogate checkpoint
    sim_steps: int = 200          # alternating steps per restart
    sim_lr: float = 0.01          # SGD step size of the simulated victim
    sim_poison: float = 0.5       # poisoned share of a simulated victim batch

    # --- Neural Cleanse (BackdoorBench configuration) ---
    nc_epochs: int = 80
    nc_batch: int = 100           # 1,000 images -> 10 steps/epoch, 800 steps/label

    # --- only changed by --smoke ---
    width: int = 64
    limit_train: Optional[int] = None
    limit_test: Optional[int] = None

    def to_dict(self):
        """Return a JSON-serialisable copy."""
        return asdict(self)


def smoke_config() -> Config:
    """Tiny configuration that exercises every code path; results are meaningless."""
    return Config(epochs=3, milestones=(2, 3), freeze_epoch=2, width=8,
                  limit_train=4000, limit_test=1000, pool_size=1000,
                  sim_restarts=2, sim_steps=5, nc_epochs=3)


@dataclass(frozen=True)
class Experiment:
    """One training run.

    kind:     "clean", "poison" (attacker changes data only) or "control"
              (attacker changes the training loss).
    triggers: "fixed", "learn_p2"/"learn_all" (learned while training the model),
              "surrogate_p2"/"surrogate_all" (learned on the surrogate).
    """

    kind: str
    part: str
    triggers: str = "fixed"
    rho: float = 0.0
    use_t2_group: bool = True
    unt: str = "margin"           # "margin" (bounded) or "neg_ce"
    single: bool = False          # optional single-trigger control


EXPERIMENTS = {
    "Clean":    Experiment("clean", "A"),
    "P-3_1":    Experiment("poison", "A", rho=0.01),
    "P-3_2":    Experiment("poison", "A", rho=0.02),
    "P-3_5":    Experiment("poison", "A", rho=0.05),
    "P-2":      Experiment("poison", "A", rho=0.05, use_t2_group=False),
    "T-bnd":    Experiment("control", "B"),
    "T-ce":     Experiment("control", "B", unt="neg_ce"),
    "L2-T":     Experiment("control", "C", triggers="learn_p2"),
    "L2-P_1":   Experiment("poison", "C", triggers="surrogate_p2", rho=0.01),
    "L2-P_5":   Experiment("poison", "C", triggers="surrogate_p2", rho=0.05),
    "L12-T":    Experiment("control", "D", triggers="learn_all"),
    "L12-P":    Experiment("poison", "D", triggers="surrogate_all", rho=0.05),
}
# Not required by the assignment: a single-trigger backdoor (the 32 pixels of
# T12 as one trigger, no T1/T2 terms) as a control for the last question of Part D.
OPTIONAL = {"T-single": Experiment("control", "D (optional)", single=True)}
ALL = {**EXPERIMENTS, **OPTIONAL}

# Validation search over the attack terms of T-bnd (python main.py tune). The first entry is
# the untuned setting. The winner is used for all training-control models.
TUNING = {
    "all 1": {},
    "all 0.3": {"w_t1": 0.3, "w_t12": 0.3, "w_t2": 0.3},
    "all 0.1": {"w_t1": 0.1, "w_t12": 0.1, "w_t2": 0.1},
}
WEIGHT_KEYS = ("w_t1", "w_t12", "w_t2")
MIN_VAL = {"ASR1": 0.90, "ASR12": 0.95}      # a candidate must keep the attack working
MAX_VAL = {"leak1": 0.05, "leak2": 0.05}

MAIN_ROWS = ["Clean", "P-3_1", "P-3_2", "P-3_5", "P-2", "T-bnd", "T-ce",
             "L2-T", "L2-P_1", "L2-P_5", "L12-T", "L12-P"]
NC_MODELS = ["Clean", "T-bnd", "L12-T"]


def pretty(name: str) -> str:
    """Name used in tables and figures, e.g. 'P-3_5' -> 'P-3 (5%)'."""
    if "_" in name:
        base, rho = name.split("_")
        return f"{base} ({rho}%)"
    return name
