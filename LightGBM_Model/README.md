# LightGBM Volatility Breakout Gate

This folder contains a walk-forward hazard model for predicting whether the
next one-minute candle is a volatility breakout, using only information known
at the close of the current minute.

## Target

The feature row is anchored at minute `t`. The label is for target minute
`t+1`.

For each candle, one-minute volatility is defined as:

```text
candle_log_range_1m = log(high / low)
```

The target minute's Q90 threshold is the 90th percentile of the prior 72
candles, excluding the target candle. A target minute is eligible when candles
`t-2:t` are all below that target-minute Q90 threshold. The model is trained
only on eligible anchor rows, so the estimated probability is:

```text
P(next minute is a volatility breakout | recent calm eligibility is true)
```

## Models

`run_model.py` trains and compares:

- LightGBM gradient-boosted decision tree.
- Logistic regression baseline.
- GARCH(1,1) volatility baseline, calibrated into event probabilities.

All model probabilities are calibrated on the validation window for each
walk-forward fold. The default calibration method is sigmoid/Platt scaling;
isotonic calibration is available with `--calibration isotonic`.

## Stale Book Handling

Two output scenarios are produced:

- `keep_stale`: keep stale book rows and include `book_depth_age_seconds`,
  `is_stale_book`, and `is_very_stale_book` as features.
- `drop_stale`: drop anchor rows where `book_depth_age_seconds > 60`.

Only anchor-time book staleness is used for filtering because that is known at
decision time. Target-minute staleness is reported in `stale_book_audit.csv`
but is not used to filter model rows.

## Run

From the project root:

```bash
Venv/bin/python LightGBM_Model/run_model.py
```

By default the script uses:

```text
data/processed/btcusdt_futures_vol_jump_dataset.parquet
```

If that file is absent, it falls back to:

```text
Data_Sourcing/BTCUSDT_1m_100d_binance.csv
```

You can pass a custom dataset:

```bash
Venv/bin/python LightGBM_Model/run_model.py --input /path/to/dataset.parquet
```

To force the model to use the same New York window even if the input dataset is
broader:

```bash
Venv/bin/python LightGBM_Model/run_model.py \
  --start 2026-03-01T00:00:00-05:00 \
  --end 2026-05-03T16:00:00-04:00
```

After rebuilding the source parquet with `Data_Sourcing/build_dataset.py`, the
plain `Venv/bin/python LightGBM_Model/run_model.py` command is enough because
the default input points at `data/processed/btcusdt_futures_vol_jump_dataset.parquet`.

On macOS, the LightGBM wheel requires `libomp`. If LightGBM fails to load with
`Library not loaded: @rpath/libomp.dylib`, install it with:

```bash
brew install libomp
```

## Outputs

All generated files are written under `LightGBM_Model/outputs/`.

Key files:

- `metrics_comparison.csv`: aggregate test metrics by model and stale-book
  scenario.
- `fold_metrics.csv`: per-fold test metrics.
- `calibration_curve.csv`: binned calibration curve data.
- `calibration_curve_plotly.html`: interactive Plotly calibration curve with
  one line per model/scenario and a perfect-calibration reference line.
- `stale_book_audit.csv`: anchor and target stale-book counts.
- `performance_analysis.md`: plain-English summary and leakage notes.
- `feature_manifest.csv`: feature availability and missingness.
- `missing_requested_features.csv`: engineered features that were all missing.
- `keep_stale/test_predictions.csv`: calibrated test probabilities when stale
  rows are kept.
- `drop_stale/test_predictions.csv`: calibrated test probabilities when stale
  rows are dropped.
- `<scenario>/lightgbm_feature_importance.csv`: mean LightGBM feature
  importance across folds.

Default metrics:

- Brier score.
- Log loss.
- Expected calibration error.
- Precision in top decile.
- Lift in top decile.
- PR-AUC.

The split is chronological walk-forward validation by default:

```text
Train 30 days -> validate/calibrate 7 days -> test 7 days -> roll forward 7 days
```
