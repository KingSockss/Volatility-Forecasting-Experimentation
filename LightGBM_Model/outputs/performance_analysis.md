# Volatility Breakout Trading Gate Analysis

Input dataset: `/Users/socks/Repositories/Volatility-Forecasting-Experimentation/data/processed/btcusdt_futures_vol_jump_dataset.parquet`

Target alignment:
- Feature row is minute `t`.
- Target minute is `t+1`.
- `q90_72_past` for the target excludes the target candle and is known at `t`.
- Hazard training keeps only rows where target minute `t+1` is eligible: candles `t-2:t` are all below that target minute's trailing Q90.
- The stale-book drop scenario removes only rows whose book was stale at anchor minute `t`; target-minute staleness is reported but not used for filtering.

Walk-forward folds used: 3
Model feature count after all-missing removal: 178

Best aggregate PR-AUC was 0.133856 from logistic_regression in the keep_stale scenario.

Metric files:
- `metrics_comparison.csv`: aggregate test metrics by model and stale-book scenario.
- `fold_metrics.csv`: per-fold test metrics.
- `calibration_curve.csv`: binned calibration data.
- `calibration_curve_plotly.html`: interactive Plotly calibration curve.
- `stale_book_audit.csv`: anchor and target stale-book counts.
- `<scenario>/test_predictions.csv`: calibrated test probabilities.
- `<scenario>/lightgbm_feature_importance.csv`: average LightGBM importances.

Stale-book summary:
- keep_stale: 67482 eligible rows, 3373 anchor-stale (5.00%), 3350 target-stale (4.96%).
- drop_stale: 64109 eligible rows, 0 anchor-stale (0.00%), 2178 target-stale (3.40%).

All requested engineered features were populated at least once.

Leakage controls:
- No random split is used.
- Calibration is fit only on each validation window.
- Test windows are never used for training, early stopping, or calibration.
- Existing future label columns in the source dataset are not used as model features.
