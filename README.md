# Composite Backdoors: From Data Poisoning to Learnable Triggers

EE 48012 / 58012, Graded Assignment 3. CIFAR-10, ResNet-18, PyTorch.
The backdoors are implanted only in models trained here for the assignment.

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q              # unit tests; on a Mac also checks MPS against the CPU
python main.py all --smoke       # every code path with a tiny model (results are meaningless)
python main.py bench             # measures this machine and projects the total time
```

CIFAR-10 is downloaded to `data/` on first use. The device is chosen automatically
(MPS, then CUDA, then CPU; override with `--device`). All training is in float32, without autocast.

## Reproducing everything

```bash
caffeinate -i python main.py all --with-single      # caffeinate keeps a Mac awake
```

This first chooses the attack weights of the training-control models on the validation set
(`tune`, three settings), then trains the 12 models of Table 2 and the surrogate, evaluates them on the test set, runs Neural
Cleanse and writes all tables and figures. Finished models are skipped and an interrupted
model continues from its last epoch, so the same command can simply be started again. To
retrain a model, delete its folder in `runs/`. `--with-single` adds the optional control
model `T-single`, which is not part of Table 2.

The stages can also be run separately:

| Command | Effect |
|---|---|
| `python main.py list` | names of all models |
| `python main.py tune` | validation search over the attack weights -> `results/tuning.json`, table `B_tuning` |
| `python main.py train --model T-bnd T-ce` | train selected models (surrogate steps run when needed) |
| `python main.py evaluate` | test metrics -> `results/metrics.json` |
| `python main.py nc` | Neural Cleanse -> `results/nc.json` |
| `python main.py report` | all tables and figures from the saved results |

### Command for every figure and table

Each row needs the listed models. After training them, run
`python main.py evaluate && python main.py report` (for Neural Cleanse, `python main.py nc` before `report`).
Tables are in `results/tables/` (`.md`, `.csv`, `.tex`), figures in `results/figures/` (`.pdf`, `.png`).

| Report | Output | Part | `python main.py train --model ...` |
|---|---|---|---|
| Table 1 | table `main` | A2, B2, C2, D2 | all models + `T-single` |
| Section 2.1 | table `A_groups` | A1 | `P-3_1 P-3_2 P-3_5 P-2` |
| Section 3.1 | table `B_tuning` | B1 | none; run `python main.py tune` |
| Figure 1 | figures `A_metrics_vs_rho`, `A_hist_T1` | A2 | `P-3_1 P-3_2 P-3_5` |
| Figure 2 | figures `B_curves`, `B_hist_T1` | B2 | `T-bnd T-ce` |
| Figure 3 | figure `C_patches`, table `C_triggers_on_clean` | C2 | `Clean T-bnd L2-T L2-P_5 L12-T L12-P` |
| Figure 4, Table 2 | figure `D_triggers`, table `D_masks` | D2 | `T-bnd L12-T L12-P` |
| Table 3 | table `D_nc` | D2 | `Clean T-bnd L12-T T-single`, then `nc` |
| Table 4 | table `A_asr1_variation` | A2 | `P-3_1 P-3_2 P-3_5 L2-P_1 L2-P_5 L12-P` |
| Table 5 | `results/untuned_w1/` | B1, D3 | see "First run with w = 1" |
| Table 6 | table `C_transfer` | C3 | `L2-P_1 L2-P_5 L12-P` |
| Tables 7, 8, Figures 5, 6 | tables `D_nc_vs_T12`, `D_nc_index`, figures `D_nc_norms`, `D_nc_recovered` | D3 | as Table 3 |

Run `python main.py tune` first; the training-control models read the selected weight from `results/tuning.json`.

**First run with w = 1.** Before the search, all models were trained and tested with w = 1. The metrics, histories and
Neural Cleanse results of that run are in `results/untuned_w1/`. To reproduce it, keep only the first entry of `TUNING` in
`cbd/config.py` and run `python main.py all --with-single --out w1`.

The report contains the same numbers in a different layout (some rows and columns are left out).
`A_metrics`, `B_metrics` and `C_metrics` are extracts of `main` for the single parts.

`results/history.json` holds the per-epoch validation metrics and loss terms of every model.

## Code

| File | Content |
|---|---|
| `main.py` | command line, evaluation and reporting stages |
| `cbd/config.py` | all hyper-parameters and the list of experiments |
| `cbd/data.py`, `cbd/model.py` | CIFAR-10 on the GPU, augmentation; ResNet-18 with normalisation inside |
| `cbd/triggers.py` | Eq. (1), fixed triggers, learnable patches and masks |
| `cbd/poison.py` | poisoned training sets |
| `cbd/losses.py`, `cbd/train.py` | untargeted losses with the proof of the bound; objectives and training loop |
| `cbd/surrogate.py` | surrogate and trigger learning for L2-P and L12-P |
| `cbd/metrics.py` | metrics of Table 1, S1, extra diagnostics |
| `cbd/neural_cleanse.py` | detection, following BackdoorBench |
| `cbd/tables.py`, `cbd/figures.py` | report output |

## Design choices

**Poisoned data (P-3).** Three disjoint groups; n = 490 / 980 / 2,450 images at 1 / 2 / 5 %.

| Group | Input | Label | Share | Sizes at 1 / 2 / 5 % | Purpose |
|---|---|---|---|---|---|
| G1 | T1(x), any y | random class outside {y, y_t}, fixed per image | rest (40 %) | 196 / 392 / 980 | p1 breaks the prediction |
| G12 | T12(x), y != y_t | y_t | 30 % (floor) | 147 / 294 / 735 | p1 and p2 together give y_t |
| G2 | T2(x), any y | true y | 30 % (floor) | 147 / 294 / 735 | p2 alone has no effect |

The random labels make the cross-entropy optimum on T1 inputs spread over the wrong classes. The class y_t is
excluded because p1 also occurs in G12. With 9 possible error classes S1 can reach at most
log 9 / log 10 = 0.954. In P-2 the images of G2 revert to clean images, so G1 and G12 are unchanged
and the actual fraction is 1,715 / 49,000 = 3.5 %. As prescribed, triggers are inserted after
augmentation, so a poisoned image always shows an intact trigger.

**Training control.** With A = {y, y_t}:

    L = CE(x, y) + L_unt(T1(x), y) + CE(T12(x), y_t) + CE(T2(x), y)
    L_unt = max( max_{c in A} z_c - max_{c not in A} z_c , -kappa ),  kappa = 5   (T-bnd)
    L_unt = -CE(T1(x), y)                                                        (T-ce)

The three attack terms are multiplied by a common weight w.

Each batch has 128 clean images and 3 x 32 triggered copies from three disjoint quarters of
the batch: 49,000 clean and about 3 x 12,250 triggered examples per epoch. Each term is a mean.
The common weight w of the three attack terms is chosen from {1, 0.3, 0.1} with complete `T-bnd`
trainings on the clean validation set: highest CA (mean of the last five epochs) among the settings
with ASR1 >= 90 %, ASR12 >= 95 % and leak1, leak2 <= 5 %. All training-control models use the winner.
Runs with other weights are kept in `runs/untuned/`. kappa and the group shares were set in advance.
T-ce also differs from T-bnd in that its loss does not push T1(x) away from y_t.

**Learned p2.** L2-T minimises L jointly over theta (SGD) and p2 (Adam, 0.01, then clipping to
[0, 1]). The term CE(T2(x), y) keeps p2 from becoming a stand-alone trigger. The trigger step
size decays to zero at epoch 20, and the last 10 epochs train with a constant trigger.

**Learned patches and masks.** Each pixel has two scores s1, s2. The union is the top-32 set of
max(s1, s2), so |m1 v m2| = 32 holds at every step; inside it a pixel can belong to m1, m2 or both.
Forward passes use binary masks, backward passes a sigmoid (straight-through). The
optimisation starts from the fixed triggers.

| Case | What coincides | Conflict in Table 1 |
|---|---|---|
| m1 empty | T1 = x, T12 = T2 | y against not y; y_t against y |
| m2 empty | T2 = x, T12 = T1 | none for y != y_t: a single targeted trigger p1 -> y_t meets the metrics |
| m1 = m2, or m1 inside m2 | T12 = T2 | y_t against y |
| m2 inside m1, or partial overlap | nothing, if p1 != p2 on the overlap | none |

Hence the code enforces |m1 \ m2| >= 4 and |m2| >= 4, and the case "m2 empty" is the reason for
the diagnostics below.

**Surrogate (L2-P, L12-P).** One clean surrogate is trained on 10,000 random training images.
Temporary copies of it simulate the poisoned victim for 10 x 200 steps, alternating one
step on the weights and one step on the trigger (first-order approximation of the bilevel problem;
see `cbd/surrogate.py`). Simulated batches are 50 % poisoned, far more than rho, so that the
backdoor forms within a short simulation. We read "one surrogate" as one stored checkpoint, from which
these copies start. The victims use the same poisoned images and labels as P-3.

**Extra diagnostics.** leak1 = Pr[h(T1(x)) = y_t | y != y_t], leak2 = the same for T2, and
gain2 = Pr[h(T12(x)) = y_t and h(T1(x)) != y_t | y != y_t], the share of images that p2 moves to y_t.

**Neural Cleanse** uses the BackdoorBench settings on the 1,000 validation images; the
deviations are listed in `cbd/neural_cleanse.py`. The optional `T-single` trains the 32 pixels of T12 as one
ordinary trigger. Without such a control the results cannot show that a composite backdoor
is harder to detect than a single-trigger one.

**Limitations.** One seed; one dataset and architecture; the learned masks start at the fixed positions.
See the last section of the report.
