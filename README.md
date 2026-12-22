# AI651 Final Project · Track D2 (METR-LA, ETTh1)

| Notebook | Experiment | Configs |
|---|---|---|
| `exp1_itransformer.ipynb` | Exp 1: distribution shift, iTransformer (METR-LA + ETTh1) | N1 z-score · N2 +APT · N3 +RevIN · N4 +RevIN+APT |
| `exp1_dlinear.ipynb` | Exp 1: distribution shift, DLinear (METR-LA + ETTh1) | N1 · N3 |
| `exp2_outages_final.ipynb` | Exp 2: sensor outages, iTransformer or DLinear (METR-LA) | M1 forward fill · M2 +mask · M3 GRIN+mask |
| `exp_shift.ipynb`, `exp2_outages.ipynb` | Mid-report versions of Exp 1 and Exp 2 | |

## Run

**Colab:** Runtime → Change runtime type → T4 GPU → edit the Settings cell → Run all.

**Local / RunPod:**
```bash
pip install torch numpy pandas matplotlib tables jupyter
jupyter nbconvert --to notebook --execute --inplace exp1_itransformer.ipynb
jupyter nbconvert --to notebook --execute --inplace exp1_dlinear.ipynb
jupyter nbconvert --to notebook --execute --inplace exp2_outages_final.ipynb
```

Datasets download automatically on first run. Re-running resumes: finished models and results are skipped.

## Controls (Settings cell, top of each notebook)

**Exp 1 (`exp1_itransformer`, `exp1_dlinear`)**

| Variable | Values | Effect |
|---|---|---|
| `DATASET` | `"METR-LA"` / `"ETTh1"` | Dataset to run |
| `DEVICE_TYPE` | `"auto"` / `"cuda"` / `"cpu"` | Device |
| `EVAL_ONLY` | `True` / `False` | True = evaluate existing checkpoints only |
| `CONFIGS`, `SEEDS`, `PRED_LENS` | lists | Configs, seeds (0–2), horizons (96, 336) |
| `SEVERITIES`, `PERTURBATIONS` | lists | Shift sizes (in training SDs) and shift types |

Outputs: `exp1_runs/<backbone>/<dataset>/` (`checkpoints/`, `evaluation/results/`, `evaluation/figures/`).

**Exp 2 (`exp2_outages_final`)**

| Variable | Values | Effect |
|---|---|---|
| `BACKBONE` | `"itransformer"` / `"dlinear"` | Forecasting model |
| `RUN_MODE` | `"mid"` / `"final"` | mid: M1, M2, seed 0. final: M1–M3, seeds 0–2 |
| `SMOKE_TEST` | `True` / `False` | Tiny run (a few minutes) to check the notebook end to end |
| `USE_DRIVE` | `True` / `False` | Save to Google Drive on Colab |
| `PROJECT_DIR_NAME` | path | Output folder; keep the same one to re-use GRIN and saved models |
| `TEST_MISSING_RATES`, `TRAIN_MISSING_RATE` | floats | Outage severity at test / training time |

Outputs: `<PROJECT_DIR_NAME>/` (`results/exp2_*results.csv`, `figures/`, `checkpoints/exp2/`).
