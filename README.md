# AI651 Final Project · Track D2 (METR-LA, iTransformer)

| Notebook | Experiment | Configs |
|---|---|---|
| `exp_shift.ipynb` | Exp 1: distribution shift (mean/variance) | N1 z-score · N2 +APT · N3 +RevIN · N4 +RevIN+APT |
| `exp2_outages.ipynb` | Exp 2: sensor outages | M1 forward fill · M2 +mask · M3 GRIN+mask |

## Run

**Colab:** Runtime → Change runtime type → T4 GPU → edit the Settings cell → Run all.

**Local / RunPod:**
```bash
pip install torch numpy pandas matplotlib tables jupyter
jupyter nbconvert --to notebook --execute --inplace exp_shift.ipynb
jupyter nbconvert --to notebook --execute --inplace exp2_outages.ipynb
```

METR-LA downloads automatically on first run. Re-running resumes: finished models and results are skipped.

## Controls (Settings cell, top of each notebook)

| Variable | Values | Effect |
|---|---|---|
| `RUN_MODE` | `"mid"` / `"final"` | mid: 2 configs, seed 0. final: all configs, seeds 0–2 (Exp 1 also adds horizon 336) |
| `SMOKE_TEST` | `True` / `False` | Tiny run (a few minutes) to check the notebook end to end |
| `EVAL_ONLY` | `True` / `False` | Exp 1 only. True = evaluate existing checkpoints only; set False to train missing ones |
| `USE_DRIVE` | `True` / `False` | Save to Google Drive on Colab |
| `PROJECT_DIR_NAME` | path | Output folder (data, checkpoints, results, figures). Exp 1 defaults to `/workspace/AI651_D2` |

Other knobs in the same cell: `SEEDS`, `CONFIGS`, `EPOCHS`, `BATCH_SIZE`, `LR`; Exp 1 `SEVERITIES`, `PERTURBATIONS`, `PRED_LENS`; Exp 2 `TEST_MISSING_RATES`, `TRAIN_MISSING_RATE`.

## Outputs (under `PROJECT_DIR_NAME`)

`results/exp{1,2}_results.csv` · `figures/*.png` · `checkpoints/exp{1,2}/`
