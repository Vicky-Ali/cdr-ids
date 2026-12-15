# Lifelong study: certified alert budgets over repeated changes

Code for the repeated-change (lifelong) part of the paper **"Certified Alert Budgets for Cloud Intrusion Detection
under Normality Shift: Training-Free Adaptation from a Single Change to Lifelong Redeployment"** (RQ2 and RQ3, and
the time-ordered check of the single-change step in RQ1). The single-change method itself is the `cdr` package in
the repository root.

A cloud deployment changes again and again (epochs `i = 1, 2, ...`). At the start of each epoch the operator
collects a small benign sample in the first `H` hours, inserts half of it into the kNN memory and certifies a
Clopper-Pearson threshold on the other half at failure level `delta_i`. With the anytime schedule
`delta_i = 6 delta / (pi^2 i^2)`, the probability that *any* epoch has an FPR above `alpha` is at most `delta`, if each
calibration sample represents the later traffic of its epoch. The experiments test this in time order (calibrate
early, test later) on two clouds.

## Folders

| Folder | Content |
|---|---|
| `cse_cic_ids2018/` | public cloud (Amazon Web Services): CSE-CIC-IDS2018, one epoch per capture day (9 changes) |
| `cidds_001/` | private cloud (OpenStack): CIDDS-001, one epoch per day from 08:00 to 08:00 (26 changes), plus weekly epochs |
| `paper/` | the result files of the runs (`results_lt/`) and the scripts that turn them into the paper's numbers, table rows and figures |

Each experiment folder is self-contained (`lifelong.py` is the same file in both):

| File | Content |
|---|---|
| `lifelong.py` | the method: kNN memory with insertion, Clopper-Pearson / conformal / empirical thresholds, the three delta schedules (`const` = Repeated CP, `K` = Horizon CP, `any` = Anytime CP), one run over all epochs, summaries with Clopper-Pearson intervals |
| `prep_cse_temporal.py`, `prep_cidds.py` | dataset zip -> time-ordered `.npz` files (benign Bernoulli sample, attacks capped per class) |
| `make_epochs.py` (CIDDS-001) | cuts the time-ordered data into daily or weekly epochs |
| `run_temporal.py` | runs the grids (`main`, `contam`, `split`, `retrain`) for the time-ordered and the random protocol; resumable |
| `analysis_*.py` | statistics (McNemar, Wilcoxon, Holm), shift per epoch, where the breaches fall, weekly variant, data checks |
| `make_report.py` | a short report of one results folder |
| `test_lifelong.py` | unit tests (`python test_lifelong.py`) |

Method codes in the code and in the paper:

| Code | Paper name | Code | Paper name |
|---|---|---|---|
| L0 frozen | Frozen | L5 CP-K | Horizon CP |
| L1 once-CP | Adapt once | L6 CP-any | **Anytime CP (proposed)** |
| L2 emp | Empirical | L7 recal-any | Anytime CP, no insertion |
| L3 conformal | Split conformal | REF oracle | Oracle (reference only) |
| L4 CP-const | Repeated CP | | |

## Data

* CSE-CIC-IDS2018, corrected release (Liu et al., 2022): `CSECICIDS2018_improved.zip` from
  <https://intrusion-detection.distrinet-research.be/CNS2022/>.
* CIDDS-001 (Ring et al., 2017): `CIDDS-001.zip` from the CIDDS page of Coburg University of Applied Sciences
  (hs-coburg.de); the technical report is at
  <https://www.hs-coburg.de/wp-content/uploads/2024/11/WISENT_cidds_Technical_Report.pdf>.

## Reproduce the runs

Python 3.12, `pip install -r ../requirements.txt`. A GPU speeds up the kNN search (PyTorch); without one the code
falls back to the CPU. The paper used 50 runs per cell (20 for retraining) on an NVIDIA RTX 3080.

```bash
# public cloud: CSE-CIC-IDS2018 (AWS)
cd cse_cic_ids2018
python test_lifelong.py
python prep_cse_temporal.py --zip <path>/CSECICIDS2018_improved.zip --out data/cse_temporal \
       --p-benign 0.05 --attack-cap 30000 --features-from features_cse2018.txt
python run_temporal.py --data data/cse_temporal --out results/temporal --grid main    --seeds 50
python run_temporal.py --data data/cse_temporal --out results/temporal --grid contam  --seeds 50
python run_temporal.py --data data/cse_temporal --out results/temporal --grid split   --seeds 50
python run_temporal.py --data data/cse_temporal --out results/temporal --grid retrain --seeds 20

# private cloud: CIDDS-001 (OpenStack)
cd ../cidds_001
python test_lifelong.py
python prep_cidds.py --zip <path>/CIDDS-001.zip --out data/cidds_prep.npz --p-benign 0.10 --attack-cap 30000
python make_epochs.py --in data/cidds_prep.npz --out data/cidds_daily  --epoch-hours 24  --start-hour 8
python make_epochs.py --in data/cidds_prep.npz --out data/cidds_weekly --epoch-hours 168 --start-hour 8 --min-benign 20000
GRID_H=2,8 GRID_N=500,1000,2000,4000 H_ABL=8 N_ABL=2000 N_RETRAIN=1000,4000 HOURLY_H=8 \
  python run_temporal.py --data data/cidds_daily --out results/daily --grid all --seeds 50 --gap-hours 4
GRID_H=24 GRID_N=1000,2000,4000 HOURLY_H=24 \
  python run_temporal.py --data data/cidds_weekly --out results/weekly --grid main --seeds 50 --gap-hours 4
```

The grids of the CSE-CIC-IDS2018 run are the defaults of `run_temporal.py` (`H` in {1, 2, 4} h, `n_new` in {200,
500, 1000, 2000}). `features_cse2018.txt` lists the 81 flow features of the paper, one per line; without it, the
prep script uses every numeric column except identifiers.

## Reproduce the paper's numbers, tables and figures

`paper/results_lt/` holds the result files of the runs exactly as they were produced. From them:

```bash
cd paper
python scripts/build_numbers_lt.py   # numbers_lt.tex / .json (every number of the lifelong part) and main table rows
python scripts/build_supp_lt.py      # supplementary table rows
python scripts/make_figures_lt.py    # Figures 2-4 (vector PDF)
```

Outputs go to `paper/` (`numbers_lt.*`), `paper/tables/` and `paper/figures/`.

## Changes made during the runs

Three bugs were found and fixed while the experiments ran; the results come from the fixed code.

* CSE-CIC-IDS2018: the Friday 23 February file contains a few benign flows whose timestamps fall outside the
  day's main recording block (before a 24-hour gap); `run_temporal.py` now starts the epoch at the main block, so
  that the collection window covers real traffic (test `test_main_block_drops_stray_timestamps`).
* CIDDS-001: an epoch whose start falls in a gap of the recording is skipped instead of being given an empty
  collection window (test `test_make_epochs_skips_epoch_starting_in_data_gap`).
* CIDDS-001: the retraining baseline crashed on the first epoch without attack flows; an empty attack set is now
  scored as empty, so that epoch's TPR is undefined, as in the main grid, and its FPR is unaffected
  (test `test_retrain_handles_epoch_without_attacks`).
