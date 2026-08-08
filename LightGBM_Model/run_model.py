#!/usr/bin/env python3
"""Walk-forward hazard model for next-minute volatility breakouts.

Rows are anchored at minute t. Features use information available no later
than the close of minute t. The hazard label and eligibility are for the next
minute, t+1.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

os.environ.setdefault(
    "MPLCONFIGDIR",
    str(Path(__file__).resolve().parents[1] / "LightGBM_Model/outputs/.matplotlib-cache"),
)
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pandas as pd
from arch import arch_model
from lightgbm import LGBMClassifier
import lightgbm as lgb
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PARQUET = PROJECT_ROOT / "data/processed/btcusdt_futures_vol_jump_dataset.parquet"
DEFAULT_CSV = PROJECT_ROOT / "Data_Sourcing/BTCUSDT_1m_100d_binance.csv"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "LightGBM_Model/outputs"

EPS = 1e-12
BOOK_LEVELS = (1, 2, 3, 4, 5)
RANDOM_STATE = 42


@dataclass(frozen=True)
class Fold:
    fold: int
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    val_start: pd.Timestamp
    val_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp


class ConstantCalibrator:
    def __init__(self, probability: float) -> None:
        self.probability = float(np.clip(probability, 1e-6, 1 - 1e-6))

    def predict_proba(self, scores: np.ndarray) -> np.ndarray:
        return np.full(len(scores), self.probability, dtype=float)


class SigmoidScoreCalibrator:
    def __init__(self, model: LogisticRegression) -> None:
        self.model = model

    def predict_proba(self, scores: np.ndarray) -> np.ndarray:
        scores_2d = np.asarray(scores, dtype=float).reshape(-1, 1)
        return self.model.predict_proba(scores_2d)[:, 1]


class IsotonicScoreCalibrator:
    def __init__(self, model: IsotonicRegression) -> None:
        self.model = model

    def predict_proba(self, scores: np.ndarray) -> np.ndarray:
        return self.model.predict(np.asarray(scores, dtype=float))


def safe_div(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    denominator = denominator.astype(float).where(denominator.astype(float).abs() > EPS)
    result = numerator.astype(float) / denominator
    return result.replace([np.inf, -np.inf], np.nan)


def safe_log_ratio(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    numerator = numerator.astype(float).where(numerator.astype(float) > 0)
    denominator = denominator.astype(float).where(denominator.astype(float) > 0)
    return np.log(numerator / denominator).replace([np.inf, -np.inf], np.nan)


def first_existing(df: pd.DataFrame, names: Iterable[str], default: float = np.nan) -> pd.Series:
    for name in names:
        if name in df.columns:
            return pd.to_numeric(df[name], errors="coerce")
    return pd.Series(default, index=df.index, dtype=float)


def ensure_numeric_column(df: pd.DataFrame, name: str) -> pd.Series:
    if name not in df.columns:
        df[name] = np.nan
    df[name] = pd.to_numeric(df[name], errors="coerce")
    return df[name]


def rolling_z(series: pd.Series, window: int, min_periods: int | None = None) -> pd.Series:
    if min_periods is None:
        min_periods = max(5, min(window, window // 3))
    mean = series.rolling(window, min_periods=min_periods).mean()
    std = series.rolling(window, min_periods=min_periods).std(ddof=0)
    return safe_div(series - mean, std)


def rolling_rv(log_return: pd.Series, window: int) -> pd.Series:
    return np.sqrt(
        log_return.pow(2).rolling(window, min_periods=max(2, window // 2)).sum()
    )


def rolling_log_range(high: pd.Series, low: pd.Series, window: int) -> pd.Series:
    high_roll = high.rolling(window, min_periods=max(1, window // 2)).max()
    low_roll = low.rolling(window, min_periods=max(1, window // 2)).min()
    return safe_log_ratio(high_roll, low_roll)


def consecutive_true(mask: pd.Series) -> pd.Series:
    clean = mask.fillna(False).astype(bool)
    groups = (~clean).cumsum()
    streak = clean.groupby(groups).cumcount() + 1
    return streak.where(clean, 0).astype(float)


def minutes_since_event(event_mask: pd.Series) -> pd.Series:
    event = event_mask.fillna(False).astype(bool).to_numpy()
    positions = np.arange(len(event), dtype=float)
    last_event = np.where(event, positions, np.nan)
    last_event = pd.Series(last_event).ffill().to_numpy()
    result = positions - last_event
    before_first = np.isnan(last_event)
    result[before_first] = np.nan
    return pd.Series(result, index=event_mask.index, dtype=float)


def probability_to_logit(probability: np.ndarray) -> np.ndarray:
    probability = np.clip(np.asarray(probability, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(probability / (1 - probability))


def clip_probability(probability: np.ndarray) -> np.ndarray:
    return np.clip(np.asarray(probability, dtype=float), 1e-6, 1 - 1e-6)


def resolve_input_path(path_arg: str | None) -> Path:
    if path_arg:
        return Path(path_arg).expanduser().resolve()
    if DEFAULT_PARQUET.exists():
        return DEFAULT_PARQUET
    return DEFAULT_CSV


def read_input(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Input dataset not found: {path}")
    if path.suffix.lower() == ".parquet":
        return pd.read_parquet(path)
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path)
    raise ValueError(f"Unsupported input format: {path}")


def parse_timestamp_bound(
    value: str,
    timezone_name: str,
    *,
    is_end: bool = False,
) -> pd.Timestamp:
    try:
        default_timezone = ZoneInfo(timezone_name)
    except ZoneInfoNotFoundError as exc:
        raise ValueError(f"Unknown timezone: {timezone_name}") from exc
    stripped = value.strip()
    date_only = len(stripped) == 10 and stripped[4] == "-" and stripped[7] == "-"
    timestamp = pd.Timestamp(stripped)
    if timestamp.tz is None:
        timestamp = timestamp.tz_localize(default_timezone)
    else:
        timestamp = timestamp.tz_convert("UTC")
    timestamp = timestamp.tz_convert("UTC")
    if is_end:
        if date_only:
            return timestamp + pd.Timedelta(days=1)
        return timestamp.floor("min") + pd.Timedelta(minutes=1)
    return timestamp.floor("min")


def filter_raw_by_time(
    df: pd.DataFrame,
    start: str | None,
    end: str | None,
    timezone_name: str,
) -> pd.DataFrame:
    if not start and not end:
        return df
    if "minute" in df.columns:
        minute = pd.to_datetime(df["minute"], utc=True)
    elif "open_time_utc" in df.columns:
        minute = pd.to_datetime(df["open_time_utc"], utc=True)
    else:
        raise ValueError("Dataset must have either 'minute' or 'open_time_utc' to filter by time.")

    mask = pd.Series(True, index=df.index)
    if start:
        mask &= minute >= parse_timestamp_bound(start, timezone_name)
    if end:
        mask &= minute < parse_timestamp_bound(end, timezone_name, is_end=True)
    filtered = df.loc[mask].copy()
    if filtered.empty:
        raise ValueError("No rows remain after applying --start/--end filters.")
    return filtered


def write_csv_atomic(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.tmp")
    df.to_csv(temporary, index=False)
    temporary.replace(path)


def add_standard_columns(df: pd.DataFrame) -> pd.DataFrame:
    work = df.copy()
    if "minute" in work.columns:
        work["minute"] = pd.to_datetime(work["minute"], utc=True)
    elif "open_time_utc" in work.columns:
        work["minute"] = pd.to_datetime(work["open_time_utc"], utc=True)
    else:
        raise ValueError("Dataset must have either 'minute' or 'open_time_utc'.")

    work = work.sort_values("minute").drop_duplicates("minute").reset_index(drop=True)

    work["_open"] = first_existing(work, ("futures_open", "open"))
    work["_high"] = first_existing(work, ("futures_high", "high"))
    work["_low"] = first_existing(work, ("futures_low", "low"))
    work["_close"] = first_existing(work, ("futures_close", "close"))
    work["_log_return"] = first_existing(work, ("log_return_1m", "log_return"))
    missing_return = work["_log_return"].isna()
    computed_return = safe_log_ratio(work["_close"], work["_close"].shift(1))
    work.loc[missing_return, "_log_return"] = computed_return.loc[missing_return]

    work["_total_volume"] = first_existing(work, ("total_qty", "futures_volume", "volume"))
    work["_total_quote_volume"] = first_existing(
        work, ("quote_volume", "futures_quote_volume", "quote_asset_volume")
    )
    work["_trade_count"] = first_existing(
        work, ("trade_count", "futures_trade_count", "number_of_trades")
    )
    work["_taker_buy_volume"] = first_existing(
        work, ("buy_qty", "futures_taker_buy_base_volume", "taker_buy_base_volume")
    )
    work["_taker_buy_quote_volume"] = first_existing(
        work,
        (
            "futures_taker_buy_quote_volume",
            "taker_buy_quote_volume",
            "premium_taker_buy_quote_volume",
        ),
    )
    work["_taker_sell_volume"] = first_existing(work, ("sell_qty",))
    work["_taker_sell_volume"] = work["_taker_sell_volume"].fillna(
        work["_total_volume"] - work["_taker_buy_volume"]
    )
    work["_taker_sell_quote_volume"] = (
        work["_total_quote_volume"] - work["_taker_buy_quote_volume"]
    )
    work["_max_trade_size"] = first_existing(work, ("max_trade_size",))
    work["_max_trade_size"] = work["_max_trade_size"].fillna(
        safe_div(work["_total_volume"], work["_trade_count"])
    )
    return work


def build_feature_frame(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str], pd.DataFrame]:
    work = add_standard_columns(df)

    open_px = work["_open"]
    high_px = work["_high"]
    low_px = work["_low"]
    close_px = work["_close"]
    log_return = work["_log_return"]

    candle_vol = safe_log_ratio(high_px, low_px).clip(lower=0)
    q90_72 = candle_vol.rolling(72, min_periods=72).quantile(0.90).shift(1)
    high_vol_candle = candle_vol > q90_72
    eligible_current = (
        candle_vol.shift(1).lt(q90_72)
        & candle_vol.shift(2).lt(q90_72)
        & candle_vol.shift(3).lt(q90_72)
    )
    breakout_current = eligible_current & high_vol_candle

    work["candle_log_range_1m"] = candle_vol
    work["q90_72_past"] = q90_72
    work["eligible_current_candle"] = eligible_current
    work["breakout_current_candle"] = breakout_current

    next_is_one_minute = work["minute"].shift(-1).eq(work["minute"] + pd.Timedelta(minutes=1))
    work["target_minute"] = work["minute"].shift(-1)
    work["eligible_target"] = eligible_current.shift(-1).where(next_is_one_minute, False)
    work["target"] = breakout_current.shift(-1).where(next_is_one_minute)
    work["target_candle_volatility"] = candle_vol.shift(-1).where(next_is_one_minute)
    work["target_q90_72_past"] = q90_72.shift(-1).where(next_is_one_minute)

    work["book_depth_age_seconds"] = first_existing(work, ("book_depth_age_seconds",))
    work["is_stale_book"] = work["book_depth_age_seconds"].gt(60).fillna(False).astype(int)
    work["is_very_stale_book"] = work["book_depth_age_seconds"].gt(120).fillna(False).astype(int)
    work["target_book_depth_age_seconds"] = work["book_depth_age_seconds"].shift(-1).where(
        next_is_one_minute
    )
    work["target_is_stale_book"] = work["is_stale_book"].shift(-1).where(next_is_one_minute)
    work["target_is_very_stale_book"] = work["is_very_stale_book"].shift(-1).where(
        next_is_one_minute
    )

    feature_columns: list[str] = []

    def add_feature(name: str, values: pd.Series | np.ndarray | float | int) -> None:
        if isinstance(values, (float, int)):
            work[name] = values
        else:
            work[name] = values
        if name not in feature_columns:
            feature_columns.append(name)

    # A) Volatility compression features.
    add_feature("rv_3m", rolling_rv(log_return, 3))
    add_feature("rv_5m", rolling_rv(log_return, 5))
    add_feature("rv_15m", rolling_rv(log_return, 15))
    add_feature("rv_30m", rolling_rv(log_return, 30))
    add_feature("rv_72m", rolling_rv(log_return, 72))
    add_feature("rv_3m_to_rv_72m", safe_div(work["rv_3m"], work["rv_72m"]))
    add_feature("rv_5m_to_rv_72m", safe_div(work["rv_5m"], work["rv_72m"]))
    add_feature("compression_score", work["rv_5m_to_rv_72m"])
    add_feature("compression_score_inverse", safe_div(work["rv_72m"], work["rv_5m"]))
    add_feature("abs_return_1m", log_return.abs())
    add_feature("return_1m", log_return)
    add_feature("return_2m", log_return.rolling(2, min_periods=2).sum())
    add_feature("return_3m", log_return.rolling(3, min_periods=2).sum())
    add_feature("abs_return_3m", work["return_3m"].abs())
    add_feature("range_1m", candle_vol)
    add_feature("range_3m", rolling_log_range(high_px, low_px, 3))
    add_feature("range_5m", rolling_log_range(high_px, low_px, 5))
    add_feature("range_72m", rolling_log_range(high_px, low_px, 72))
    add_feature("range_5m_to_range_72m", safe_div(work["range_5m"], work["range_72m"]))
    add_feature("time_since_last_outbreak", minutes_since_event(breakout_current))
    add_feature(
        "num_high_vol_candles_last_72",
        high_vol_candle.astype(float).rolling(72, min_periods=10).sum(),
    )
    add_feature("quiet_streak_length", consecutive_true(candle_vol.lt(q90_72)))

    # B) Trade flow tension features.
    total_volume = work["_total_volume"]
    taker_buy_volume = work["_taker_buy_volume"]
    taker_sell_volume = work["_taker_sell_volume"]
    signed_volume = taker_buy_volume - taker_sell_volume
    trade_count = work["_trade_count"]
    max_trade_size = work["_max_trade_size"]
    add_feature("taker_buy_ratio", safe_div(taker_buy_volume, total_volume))
    add_feature("taker_sell_ratio", 1 - work["taker_buy_ratio"])
    add_feature("signed_volume", signed_volume)
    add_feature("signed_volume_z_15m", rolling_z(signed_volume, 15))
    add_feature("signed_volume_z_72m", rolling_z(signed_volume, 72))
    add_feature("abs_signed_volume", signed_volume.abs())
    add_feature("abs_signed_volume_z_15m", rolling_z(work["abs_signed_volume"], 15))
    add_feature("abs_signed_volume_z_72m", rolling_z(work["abs_signed_volume"], 72))
    add_feature("trade_count", trade_count)
    add_feature("trade_count_z_15m", rolling_z(trade_count, 15))
    add_feature("trade_count_z_72m", rolling_z(trade_count, 72))
    add_feature("volume", total_volume)
    add_feature("volume_z_15m", rolling_z(total_volume, 15))
    add_feature("volume_z_72m", rolling_z(total_volume, 72))
    add_feature("avg_trade_size", safe_div(total_volume, trade_count))
    add_feature("max_trade_size", max_trade_size)
    add_feature("max_trade_size_z_72m", rolling_z(max_trade_size, 72))
    add_feature("max_trade_size_to_volume", safe_div(max_trade_size, total_volume))
    add_feature("large_trade_share", work["max_trade_size_to_volume"])

    # C) Separate upside and downside pressure.
    add_feature("buy_pressure", work["taker_buy_ratio"])
    add_feature("sell_pressure", work["taker_sell_ratio"])
    add_feature("buy_pressure_z_15m", rolling_z(work["buy_pressure"], 15))
    add_feature("sell_pressure_z_15m", rolling_z(work["sell_pressure"], 15))
    add_feature("buy_pressure_z", work["buy_pressure_z_15m"])
    add_feature("sell_pressure_z", work["sell_pressure_z_15m"])
    add_feature("buy_volume_z_15m", rolling_z(taker_buy_volume, 15))
    add_feature("sell_volume_z_15m", rolling_z(taker_sell_volume, 15))

    # D) Book depth features and transforms.
    for level in BOOK_LEVELS:
        bid_depth = ensure_numeric_column(work, f"bid_depth_pct_{level}")
        ask_depth = ensure_numeric_column(work, f"ask_depth_pct_{level}")
        bid_notional = ensure_numeric_column(work, f"bid_notional_pct_{level}")
        ask_notional = ensure_numeric_column(work, f"ask_notional_pct_{level}")

        add_feature(f"bid_depth_pct_{level}", bid_depth)
        add_feature(f"ask_depth_pct_{level}", ask_depth)
        add_feature(f"bid_notional_pct_{level}", bid_notional)
        add_feature(f"ask_notional_pct_{level}", ask_notional)

        if f"depth_imbalance_pct_{level}" not in work:
            work[f"depth_imbalance_pct_{level}"] = safe_div(
                bid_depth - ask_depth, bid_depth + ask_depth
            )
        if f"notional_imbalance_pct_{level}" not in work:
            work[f"notional_imbalance_pct_{level}"] = safe_div(
                bid_notional - ask_notional, bid_notional + ask_notional
            )
        add_feature(f"depth_imbalance_pct_{level}", ensure_numeric_column(work, f"depth_imbalance_pct_{level}"))
        add_feature(
            f"notional_imbalance_pct_{level}",
            ensure_numeric_column(work, f"notional_imbalance_pct_{level}"),
        )
        add_feature(f"total_depth_{level}", bid_depth + ask_depth)
        add_feature(f"total_notional_{level}", bid_notional + ask_notional)
        add_feature(f"bid_thinness_{level}", safe_div(pd.Series(1.0, index=work.index), bid_depth))
        add_feature(f"ask_thinness_{level}", safe_div(pd.Series(1.0, index=work.index), ask_depth))
        add_feature(f"bid_share_{level}", safe_div(bid_depth, work[f"total_depth_{level}"]))
        add_feature(f"ask_share_{level}", safe_div(ask_depth, work[f"total_depth_{level}"]))

    bid_depth_drop = work["bid_depth_pct_1"].shift(1) - work["bid_depth_pct_1"]
    ask_depth_drop = work["ask_depth_pct_1"].shift(1) - work["ask_depth_pct_1"]
    add_feature("bid_depth_drop_z", rolling_z(bid_depth_drop, 72))
    add_feature("ask_depth_drop_z", rolling_z(ask_depth_drop, 72))

    # E) Flow divided by opposite-sided liquidity.
    add_feature("buy_volume_to_ask_depth_1", safe_div(taker_buy_volume, work["ask_depth_pct_1"]))
    add_feature(
        "buy_volume_to_ask_notional_1",
        safe_div(work["_taker_buy_quote_volume"], work["ask_notional_pct_1"]),
    )
    add_feature("max_trade_to_ask_depth_1", safe_div(max_trade_size, work["ask_depth_pct_1"]))
    add_feature("sell_volume_to_bid_depth_1", safe_div(taker_sell_volume, work["bid_depth_pct_1"]))
    add_feature(
        "sell_volume_to_bid_notional_1",
        safe_div(work["_taker_sell_quote_volume"], work["bid_notional_pct_1"]),
    )
    add_feature("max_trade_to_bid_depth_1", safe_div(max_trade_size, work["bid_depth_pct_1"]))

    # F) Depth slope, liquidity wall, and cliff features.
    add_feature("bid_depth_slope", work["bid_depth_pct_5"] - work["bid_depth_pct_1"])
    add_feature("ask_depth_slope", work["ask_depth_pct_5"] - work["ask_depth_pct_1"])
    add_feature("bid_depth_concentration", safe_div(work["bid_depth_pct_1"], work["bid_depth_pct_5"]))
    add_feature("ask_depth_concentration", safe_div(work["ask_depth_pct_1"], work["ask_depth_pct_5"]))
    add_feature(
        "bid_notional_concentration",
        safe_div(work["bid_notional_pct_1"], work["bid_notional_pct_5"]),
    )
    add_feature(
        "ask_notional_concentration",
        safe_div(work["ask_notional_pct_1"], work["ask_notional_pct_5"]),
    )
    for upper, lower in ((2, 1), (3, 2), (4, 3), (5, 4)):
        add_feature(
            f"bid_depth_{upper}_minus_{lower}",
            work[f"bid_depth_pct_{upper}"] - work[f"bid_depth_pct_{lower}"],
        )
        add_feature(
            f"ask_depth_{upper}_minus_{lower}",
            work[f"ask_depth_pct_{upper}"] - work[f"ask_depth_pct_{lower}"],
        )

    # G) Liquidity change features.
    add_feature("delta_bid_depth_1m", work["bid_depth_pct_1"].diff(1))
    add_feature("delta_ask_depth_1m", work["ask_depth_pct_1"].diff(1))
    add_feature("delta_total_depth_1m", work["total_depth_1"].diff(1))
    add_feature("delta_bid_depth_3m", work["bid_depth_pct_1"].diff(3))
    add_feature("delta_ask_depth_3m", work["ask_depth_pct_1"].diff(3))
    add_feature("delta_total_depth_3m", work["total_depth_1"].diff(3))
    add_feature("total_depth_change_3m", work["delta_total_depth_3m"])
    add_feature(
        "bid_depth_pct_change_3m",
        safe_div(work["bid_depth_pct_1"], work["bid_depth_pct_1"].shift(3)) - 1,
    )
    add_feature(
        "ask_depth_pct_change_3m",
        safe_div(work["ask_depth_pct_1"], work["ask_depth_pct_1"].shift(3)) - 1,
    )
    add_feature(
        "total_depth_pct_change_3m",
        safe_div(work["total_depth_1"], work["total_depth_1"].shift(3)) - 1,
    )
    add_feature("total_depth_1_z_72m", rolling_z(work["total_depth_1"], 72))
    add_feature("liquidity_drought_z", work["total_depth_1_z_72m"])
    add_feature(
        "liquidity_withdrawal_3m",
        safe_div(work["total_depth_1"], work["total_depth_1"].rolling(15, min_periods=5).mean()),
    )

    # H) Book-flow disagreement features.
    low_abs_threshold = work["abs_return_1m"].rolling(72, min_periods=20).median().shift(1)
    add_feature("low_abs_return", work["abs_return_1m"].le(low_abs_threshold).astype(float))
    add_feature(
        "buy_pressure_with_thin_asks",
        work["buy_pressure_z_15m"] * work["ask_thinness_1"],
    )
    add_feature(
        "sell_pressure_with_thin_bids",
        work["sell_pressure_z_15m"] * work["bid_thinness_1"],
    )
    add_feature(
        "buy_pressure_absorbed",
        work["buy_pressure_z_15m"] * work["ask_depth_pct_1"] * work["low_abs_return"],
    )
    add_feature(
        "sell_pressure_absorbed",
        work["sell_pressure_z_15m"] * work["bid_depth_pct_1"] * work["low_abs_return"],
    )
    add_feature("abs_return_z_15m", rolling_z(work["abs_return_1m"], 15))
    add_feature(
        "flow_price_divergence",
        safe_div(work["abs_signed_volume_z_15m"], work["abs_return_z_15m"].abs()),
    )

    # I) Return and candle-structure features.
    add_feature("high_low_range", candle_vol)
    add_feature("close_open_body", safe_log_ratio(close_px, open_px))
    add_feature("upper_wick", safe_log_ratio(high_px, pd.concat([open_px, close_px], axis=1).max(axis=1)))
    add_feature("lower_wick", safe_log_ratio(pd.concat([open_px, close_px], axis=1).min(axis=1), low_px))
    add_feature("close_position_in_range", safe_div(close_px - low_px, high_px - low_px).fillna(0.5))

    # J) Premium and perp-specific features.
    mark_close = first_existing(work, ("mark_close",))
    index_close = first_existing(work, ("index_close",))
    premium_close = first_existing(work, ("premium_close",))
    premium = safe_div(mark_close, index_close) - 1
    premium = premium.fillna(premium_close)
    add_feature("mark_index_spread", mark_close - index_close)
    add_feature("premium", premium)
    add_feature("premium_z_72m", rolling_z(work["premium"], 72))
    add_feature("premium_change_1m", work["premium"].diff(1))
    add_feature("premium_change_5m", work["premium"].diff(5))
    funding_rate = first_existing(work, ("funding_rate",))
    add_feature("funding_rate", funding_rate)
    add_feature("funding_rate_change", funding_rate.diff(1))
    add_feature("premium_acceleration", work["premium_change_1m"].diff(1))
    add_feature("premium_return_divergence", work["premium_change_1m"] - work["return_1m"])

    # K) Time session features.
    minute = work["minute"]
    hour_decimal = minute.dt.hour + minute.dt.minute / 60.0
    add_feature("hour_of_day_sin", np.sin(2 * np.pi * hour_decimal / 24.0))
    add_feature("hour_of_day_cos", np.cos(2 * np.pi * hour_decimal / 24.0))
    add_feature("day_of_week", minute.dt.dayofweek.astype(float))
    add_feature("is_asia_session", minute.dt.hour.between(0, 7).astype(int))
    add_feature("is_europe_session", minute.dt.hour.between(7, 15).astype(int))
    add_feature("is_us_session", minute.dt.hour.between(13, 20).astype(int))

    # Book freshness features.
    add_feature("book_depth_age_seconds", work["book_depth_age_seconds"])
    add_feature("is_stale_book", work["is_stale_book"])
    add_feature("is_very_stale_book", work["is_very_stale_book"])

    # Side-specific break pressure features.
    add_feature("total_depth_thinness_1", safe_div(pd.Series(1.0, index=work.index), work["total_depth_1"]))
    add_feature(
        "upside_break_pressure",
        work["buy_volume_z_15m"]
        * work["ask_thinness_1"]
        * work["trade_count_z_15m"]
        * work["compression_score_inverse"],
    )
    add_feature(
        "downside_break_pressure",
        work["sell_volume_z_15m"]
        * work["bid_thinness_1"]
        * work["trade_count_z_15m"]
        * work["compression_score_inverse"],
    )
    add_feature(
        "general_break_pressure",
        work["abs_signed_volume_z_15m"]
        * work["total_depth_thinness_1"]
        * work["trade_count_z_15m"]
        * work["compression_score_inverse"],
    )

    work[feature_columns] = work[feature_columns].replace([np.inf, -np.inf], np.nan)

    manifest = build_feature_manifest(work, feature_columns)
    usable_feature_columns = [
        column
        for column in feature_columns
        if column in work.columns and work[column].notna().any()
    ]
    return work, usable_feature_columns, manifest


def build_feature_manifest(work: pd.DataFrame, feature_columns: list[str]) -> pd.DataFrame:
    rows = []
    for column in feature_columns:
        availability = "available"
        if column not in work.columns:
            availability = "not_created"
            non_null = 0
            missing_rate = 1.0
        else:
            non_null = int(work[column].notna().sum())
            missing_rate = float(work[column].isna().mean())
            if non_null == 0:
                availability = "all_missing"
        rows.append(
            {
                "feature": column,
                "availability": availability,
                "non_null_rows": non_null,
                "missing_rate": missing_rate,
            }
        )
    return pd.DataFrame(rows)


def make_walk_forward_folds(
    df: pd.DataFrame,
    train_days: int,
    val_days: int,
    test_days: int,
    step_days: int,
) -> list[Fold]:
    start = df["minute"].min()
    end = df["minute"].max()
    folds: list[Fold] = []
    fold_start = start
    fold_idx = 1
    while True:
        train_start = fold_start
        train_end = train_start + pd.Timedelta(days=train_days)
        val_start = train_end
        val_end = val_start + pd.Timedelta(days=val_days)
        test_start = val_end
        test_end = test_start + pd.Timedelta(days=test_days)
        if test_start > end or test_end > end + pd.Timedelta(minutes=1):
            break
        folds.append(
            Fold(
                fold=fold_idx,
                train_start=train_start,
                train_end=train_end,
                val_start=val_start,
                val_end=val_end,
                test_start=test_start,
                test_end=test_end,
            )
        )
        fold_start += pd.Timedelta(days=step_days)
        fold_idx += 1
    return folds


def fold_masks(df: pd.DataFrame, fold: Fold) -> tuple[pd.Series, pd.Series, pd.Series]:
    minute = df["minute"]
    train_mask = minute.ge(fold.train_start) & minute.lt(fold.train_end)
    val_mask = minute.ge(fold.val_start) & minute.lt(fold.val_end)
    test_mask = minute.ge(fold.test_start) & minute.lt(fold.test_end)
    return train_mask, val_mask, test_mask


def fit_score_calibrator(
    scores: np.ndarray,
    y: np.ndarray,
    method: str,
) -> ConstantCalibrator | SigmoidScoreCalibrator | IsotonicScoreCalibrator:
    scores = np.asarray(scores, dtype=float)
    y = np.asarray(y, dtype=int)
    valid = np.isfinite(scores) & np.isfinite(y)
    scores = scores[valid]
    y = y[valid]
    if len(y) == 0 or len(np.unique(y)) < 2:
        return ConstantCalibrator(float(np.mean(y)) if len(y) else 0.0)
    if method == "isotonic":
        model = IsotonicRegression(out_of_bounds="clip", y_min=1e-6, y_max=1 - 1e-6)
        model.fit(scores, y)
        return IsotonicScoreCalibrator(model)
    model = LogisticRegression(max_iter=2000, random_state=RANDOM_STATE)
    model.fit(scores.reshape(-1, 1), y)
    return SigmoidScoreCalibrator(model)


def make_lightgbm_model(y_train: pd.Series) -> LGBMClassifier:
    pos = int(y_train.sum())
    neg = int(len(y_train) - pos)
    scale_pos_weight = max(1.0, neg / max(pos, 1))
    return LGBMClassifier(
        objective="binary",
        n_estimators=800,
        learning_rate=0.03,
        num_leaves=31,
        min_child_samples=50,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        scale_pos_weight=scale_pos_weight,
        random_state=RANDOM_STATE,
        n_jobs=1,
        verbosity=-1,
    )


def make_logistic_model() -> Pipeline:
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "logistic",
                LogisticRegression(
                    max_iter=3000,
                    class_weight="balanced",
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )


def fit_lightgbm(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
) -> LGBMClassifier:
    model = make_lightgbm_model(y_train)
    callbacks = [lgb.early_stopping(stopping_rounds=50, verbose=False)]
    if y_val.nunique() < 2:
        model.fit(X_train, y_train)
    else:
        model.fit(
            X_train,
            y_train,
            eval_set=[(X_val, y_val)],
            eval_metric="binary_logloss",
            callbacks=callbacks,
        )
    return model


def garch_forecast_scores(df: pd.DataFrame, fold: Fold) -> pd.Series:
    """Return one-step-ahead conditional volatility forecasts by anchor row.

    The GARCH model is fit only on returns inside the training window. Forecasts
    for validation and test rows are recursively updated with returns observed
    at each anchor minute, which are available before predicting t+1.
    """
    train_mask, _, _ = fold_masks(df, fold)
    returns_pct = pd.to_numeric(df["return_1m"], errors="coerce") * 100.0
    train_returns = returns_pct[train_mask & returns_pct.notna()]
    output = pd.Series(np.nan, index=df.index, dtype=float)
    if len(train_returns) < 200:
        fallback = df["rv_5m"].fillna(df["rv_15m"]) * 100.0
        return fallback

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            model = arch_model(
                train_returns,
                mean="Constant",
                vol="GARCH",
                p=1,
                o=0,
                q=1,
                dist="normal",
                rescale=False,
            )
            fit = model.fit(disp="off", show_warning=False)
            params = fit.params
            mu = float(params.get("mu", 0.0))
            omega = float(params.get("omega", train_returns.var()))
            alpha = float(params.get("alpha[1]", 0.05))
            beta = float(params.get("beta[1]", 0.90))
        except Exception:
            fallback = df["rv_5m"].fillna(df["rv_15m"]) * 100.0
            return fallback

    sequence_mask = df["minute"].ge(fold.train_start) & df["minute"].lt(fold.test_end)
    sequence_idx = df.index[sequence_mask].to_numpy()
    if len(sequence_idx) == 0:
        return output

    unconditional_var = float(train_returns.var())
    if not np.isfinite(unconditional_var) or unconditional_var <= 0:
        unconditional_var = 1e-6
    sigma2_current = unconditional_var
    for idx in sequence_idx:
        ret = returns_pct.loc[idx]
        if not np.isfinite(ret):
            ret = mu
        eps = ret - mu
        sigma2_next = omega + alpha * eps * eps + beta * sigma2_current
        if not np.isfinite(sigma2_next) or sigma2_next <= 0:
            sigma2_next = sigma2_current
        output.loc[idx] = math.sqrt(max(sigma2_next, 1e-12))
        sigma2_current = sigma2_next
    return output


def precision_and_lift_top_decile(y_true: np.ndarray, y_prob: np.ndarray) -> tuple[float, float]:
    if len(y_true) == 0:
        return np.nan, np.nan
    n_top = max(1, int(math.ceil(0.10 * len(y_true))))
    order = np.argsort(-y_prob)
    top = y_true[order[:n_top]]
    precision = float(np.mean(top))
    base_rate = float(np.mean(y_true))
    lift = precision / base_rate if base_rate > 0 else np.nan
    return precision, lift


def expected_calibration_error(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> float:
    if len(y_true) == 0:
        return np.nan
    y_true = np.asarray(y_true, dtype=float)
    y_prob = clip_probability(y_prob)
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_ids = np.digitize(y_prob, bin_edges[1:-1], right=True)
    ece = 0.0
    for bin_id in range(n_bins):
        mask = bin_ids == bin_id
        if not mask.any():
            continue
        confidence = float(y_prob[mask].mean())
        accuracy = float(y_true[mask].mean())
        ece += (mask.mean()) * abs(accuracy - confidence)
    return float(ece)


def metrics_for_predictions(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int,
) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=int)
    y_prob = clip_probability(y_prob)
    precision_top, lift_top = precision_and_lift_top_decile(y_true, y_prob)
    if len(np.unique(y_true)) < 2:
        pr_auc = np.nan
        logloss = np.nan
    else:
        pr_auc = float(average_precision_score(y_true, y_prob))
        logloss = float(log_loss(y_true, y_prob, labels=[0, 1]))
    return {
        "rows": int(len(y_true)),
        "positive_rows": int(y_true.sum()),
        "base_rate": float(y_true.mean()) if len(y_true) else np.nan,
        "brier_score": float(brier_score_loss(y_true, y_prob)) if len(y_true) else np.nan,
        "log_loss": logloss,
        "expected_calibration_error": expected_calibration_error(y_true, y_prob, n_bins),
        "precision_top_decile": precision_top,
        "lift_top_decile": lift_top,
        "pr_auc": pr_auc,
    }


def calibration_curve_rows(
    predictions: pd.DataFrame,
    n_bins: int,
) -> pd.DataFrame:
    rows = []
    for (scenario, model), group in predictions.groupby(["scenario", "model"], sort=True):
        y = group["y_true"].astype(float).to_numpy()
        p = clip_probability(group["y_prob"].to_numpy())
        bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
        bin_ids = np.digitize(p, bin_edges[1:-1], right=True)
        for bin_id in range(n_bins):
            mask = bin_ids == bin_id
            if not mask.any():
                continue
            rows.append(
                {
                    "scenario": scenario,
                    "model": model,
                    "bin": bin_id + 1,
                    "bin_left": bin_edges[bin_id],
                    "bin_right": bin_edges[bin_id + 1],
                    "rows": int(mask.sum()),
                    "mean_predicted_probability": float(p[mask].mean()),
                    "observed_event_rate": float(y[mask].mean()),
                }
            )
    return pd.DataFrame(rows)


def scenario_frame(df: pd.DataFrame, scenario: str) -> pd.DataFrame:
    eligible = df["eligible_target"].fillna(False).astype(bool)
    target_known = df["target"].notna()
    mask = eligible & target_known
    if scenario == "drop_stale":
        mask = mask & ~df["is_stale_book"].fillna(False).astype(bool)
    elif scenario != "keep_stale":
        raise ValueError(f"Unknown scenario: {scenario}")
    return df.loc[mask].copy()


def train_and_score_scenario(
    scenario: str,
    full_df: pd.DataFrame,
    feature_columns: list[str],
    folds: list[Fold],
    calibration_method: str,
    n_bins: int,
    output_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    model_df = scenario_frame(full_df, scenario)
    if model_df.empty:
        raise ValueError(f"No eligible rows for scenario {scenario}.")

    predictions: list[pd.DataFrame] = []
    fold_metrics: list[dict[str, object]] = []
    feature_importance_rows: list[dict[str, object]] = []

    for fold in folds:
        train_mask, val_mask, test_mask = fold_masks(model_df, fold)
        train = model_df.loc[train_mask]
        val = model_df.loc[val_mask]
        test = model_df.loc[test_mask]

        if (
            len(train) < 500
            or len(val) < 100
            or len(test) < 100
            or train["target"].nunique() < 2
            or val["target"].nunique() < 2
        ):
            continue

        X_train = train[feature_columns]
        y_train = train["target"].astype(int)
        X_val = val[feature_columns]
        y_val = val["target"].astype(int)
        X_test = test[feature_columns]
        y_test = test["target"].astype(int)

        lgbm_model = fit_lightgbm(X_train, y_train, X_val, y_val)
        lgbm_val_raw_prob = lgbm_model.predict_proba(X_val)[:, 1]
        lgbm_test_raw_prob = lgbm_model.predict_proba(X_test)[:, 1]
        lgbm_calibrator = fit_score_calibrator(
            probability_to_logit(lgbm_val_raw_prob),
            y_val.to_numpy(),
            calibration_method,
        )
        lgbm_test_prob = lgbm_calibrator.predict_proba(probability_to_logit(lgbm_test_raw_prob))
        predictions.append(
            prediction_frame(scenario, "lightgbm", fold, test, y_test, lgbm_test_prob, lgbm_test_raw_prob)
        )
        fold_metrics.append(
            fold_metric_row(scenario, "lightgbm", fold, y_test, lgbm_test_prob, n_bins)
        )

        booster = lgbm_model.booster_
        split_importance = booster.feature_importance(importance_type="split")
        gain_importance = booster.feature_importance(importance_type="gain")
        for feature, split, gain in zip(feature_columns, split_importance, gain_importance):
            feature_importance_rows.append(
                {
                    "scenario": scenario,
                    "fold": fold.fold,
                    "feature": feature,
                    "split_importance": int(split),
                    "gain_importance": float(gain),
                }
            )

        logistic_model = make_logistic_model()
        logistic_model.fit(X_train, y_train)
        logit_val_raw_prob = logistic_model.predict_proba(X_val)[:, 1]
        logit_test_raw_prob = logistic_model.predict_proba(X_test)[:, 1]
        logit_calibrator = fit_score_calibrator(
            probability_to_logit(logit_val_raw_prob),
            y_val.to_numpy(),
            calibration_method,
        )
        logit_test_prob = logit_calibrator.predict_proba(probability_to_logit(logit_test_raw_prob))
        predictions.append(
            prediction_frame(
                scenario,
                "logistic_regression",
                fold,
                test,
                y_test,
                logit_test_prob,
                logit_test_raw_prob,
            )
        )
        fold_metrics.append(
            fold_metric_row(scenario, "logistic_regression", fold, y_test, logit_test_prob, n_bins)
        )

        garch_scores_full = garch_forecast_scores(full_df, fold)
        garch_val_scores = np.log(
            garch_scores_full.reindex(val.index).astype(float).replace(0, np.nan).to_numpy()
        )
        garch_test_scores = np.log(
            garch_scores_full.reindex(test.index).astype(float).replace(0, np.nan).to_numpy()
        )
        finite_val = np.isfinite(garch_val_scores)
        finite_test = np.isfinite(garch_test_scores)
        if finite_val.sum() > 0 and finite_test.sum() > 0:
            garch_calibrator = fit_score_calibrator(
                garch_val_scores[finite_val],
                y_val.to_numpy()[finite_val],
                calibration_method,
            )
            garch_prob = np.full(len(test), np.nan, dtype=float)
            garch_prob[finite_test] = garch_calibrator.predict_proba(garch_test_scores[finite_test])
            if np.isnan(garch_prob).any():
                fill = float(np.nanmean(garch_prob)) if np.isfinite(np.nanmean(garch_prob)) else y_val.mean()
                garch_prob = np.nan_to_num(garch_prob, nan=fill)
            predictions.append(
                prediction_frame(
                    scenario,
                    "garch_1_1",
                    fold,
                    test,
                    y_test,
                    garch_prob,
                    np.exp(garch_test_scores),
                )
            )
            fold_metrics.append(
                fold_metric_row(scenario, "garch_1_1", fold, y_test, garch_prob, n_bins)
            )

    if not predictions:
        raise ValueError(f"No folds had enough data and class variation for scenario {scenario}.")

    scenario_predictions = pd.concat(predictions, ignore_index=True)
    scenario_fold_metrics = pd.DataFrame(fold_metrics)
    scenario_importance = pd.DataFrame(feature_importance_rows)

    scenario_dir = output_dir / scenario
    scenario_dir.mkdir(parents=True, exist_ok=True)
    write_csv_atomic(scenario_predictions, scenario_dir / "test_predictions.csv")
    write_csv_atomic(scenario_fold_metrics, scenario_dir / "fold_metrics.csv")
    if not scenario_importance.empty:
        importance_summary = (
            scenario_importance.groupby(["scenario", "feature"], as_index=False)
            .agg(
                split_importance_mean=("split_importance", "mean"),
                gain_importance_mean=("gain_importance", "mean"),
                folds=("fold", "nunique"),
            )
            .sort_values("gain_importance_mean", ascending=False)
        )
        write_csv_atomic(importance_summary, scenario_dir / "lightgbm_feature_importance.csv")

    return scenario_predictions, scenario_fold_metrics, scenario_importance


def prediction_frame(
    scenario: str,
    model: str,
    fold: Fold,
    test: pd.DataFrame,
    y_test: pd.Series,
    calibrated_probability: np.ndarray,
    raw_score: np.ndarray,
) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "scenario": scenario,
            "model": model,
            "fold": fold.fold,
            "minute": test["minute"].to_numpy(),
            "target_minute": test["target_minute"].to_numpy(),
            "y_true": y_test.to_numpy(dtype=int),
            "y_prob": clip_probability(calibrated_probability),
            "raw_score": raw_score,
            "book_depth_age_seconds": test["book_depth_age_seconds"].to_numpy(),
            "is_stale_book": test["is_stale_book"].to_numpy(),
            "target_book_depth_age_seconds": test["target_book_depth_age_seconds"].to_numpy(),
            "target_is_stale_book": test["target_is_stale_book"].to_numpy(),
            "target_is_very_stale_book": test["target_is_very_stale_book"].to_numpy(),
            "target_candle_volatility": test["target_candle_volatility"].to_numpy(),
            "target_q90_72_past": test["target_q90_72_past"].to_numpy(),
        }
    )


def fold_metric_row(
    scenario: str,
    model: str,
    fold: Fold,
    y_test: pd.Series,
    y_prob: np.ndarray,
    n_bins: int,
) -> dict[str, object]:
    metrics = metrics_for_predictions(y_test.to_numpy(dtype=int), y_prob, n_bins)
    return {
        "scenario": scenario,
        "model": model,
        **asdict(fold),
        **metrics,
    }


def aggregate_metrics(predictions: pd.DataFrame, n_bins: int) -> pd.DataFrame:
    rows = []
    for (scenario, model), group in predictions.groupby(["scenario", "model"], sort=True):
        metrics = metrics_for_predictions(
            group["y_true"].to_numpy(dtype=int),
            group["y_prob"].to_numpy(dtype=float),
            n_bins,
        )
        rows.append({"scenario": scenario, "model": model, **metrics})
    return pd.DataFrame(rows).sort_values(["scenario", "pr_auc"], ascending=[True, False])


def stale_book_audit(full_df: pd.DataFrame, predictions: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for scenario in ("keep_stale", "drop_stale"):
        scenario_all = scenario_frame(full_df, scenario)
        rows.append(stale_row(scenario, "all_eligible_anchor_rows", scenario_all))
    for (scenario, model), group in predictions.groupby(["scenario", "model"], sort=True):
        rows.append(
            {
                "scenario": scenario,
                "model": model,
                "scope": "test_predictions",
                "rows": int(len(group)),
                "anchor_stale_rows": int(group["is_stale_book"].fillna(0).astype(bool).sum()),
                "anchor_stale_rate": float(group["is_stale_book"].fillna(0).astype(bool).mean()),
                "target_stale_rows": int(group["target_is_stale_book"].fillna(0).astype(bool).sum()),
                "target_stale_rate": float(group["target_is_stale_book"].fillna(0).astype(bool).mean()),
                "target_very_stale_rows": int(
                    group["target_is_very_stale_book"].fillna(0).astype(bool).sum()
                ),
                "target_very_stale_rate": float(
                    group["target_is_very_stale_book"].fillna(0).astype(bool).mean()
                ),
            }
        )
    return pd.DataFrame(rows)


def stale_row(scenario: str, scope: str, df: pd.DataFrame) -> dict[str, object]:
    return {
        "scenario": scenario,
        "model": "all",
        "scope": scope,
        "rows": int(len(df)),
        "anchor_stale_rows": int(df["is_stale_book"].fillna(0).astype(bool).sum()),
        "anchor_stale_rate": float(df["is_stale_book"].fillna(0).astype(bool).mean()) if len(df) else np.nan,
        "target_stale_rows": int(df["target_is_stale_book"].fillna(0).astype(bool).sum()),
        "target_stale_rate": float(df["target_is_stale_book"].fillna(0).astype(bool).mean()) if len(df) else np.nan,
        "target_very_stale_rows": int(df["target_is_very_stale_book"].fillna(0).astype(bool).sum()),
        "target_very_stale_rate": float(df["target_is_very_stale_book"].fillna(0).astype(bool).mean())
        if len(df)
        else np.nan,
    }


def write_calibration_plot(curve: pd.DataFrame, output_dir: Path) -> None:
    if curve.empty:
        return
    os.environ.setdefault("MPLCONFIGDIR", str(output_dir / ".matplotlib-cache"))
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return
    fig, ax = plt.subplots(figsize=(9, 7))
    for (scenario, model), group in curve.groupby(["scenario", "model"], sort=True):
        label = f"{scenario} / {model}"
        ax.plot(
            group["mean_predicted_probability"],
            group["observed_event_rate"],
            marker="o",
            linewidth=1.5,
            label=label,
        )
    ax.plot([0, 1], [0, 1], color="black", linestyle="--", linewidth=1)
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Observed event rate")
    ax.set_title("Calibration curve by stale-book scenario")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_dir / "calibration_curve.png", dpi=180)
    plt.close(fig)


def write_calibration_plotly(curve: pd.DataFrame, output_dir: Path) -> None:
    if curve.empty:
        return
    try:
        import plotly.graph_objects as go
    except Exception:
        return

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            line={"color": "rgba(40,40,40,0.55)", "dash": "dash", "width": 1.5},
            name="Perfect calibration",
            hovertemplate="Perfect calibration<br>Predicted=%{x:.3f}<br>Observed=%{y:.3f}<extra></extra>",
        )
    )

    for (scenario, model), group in curve.groupby(["scenario", "model"], sort=True):
        ordered = group.sort_values("mean_predicted_probability")
        label = f"{scenario} / {model}"
        hover_text = [
            (
                f"{label}<br>"
                f"Bin {int(row.bin)}: [{row.bin_left:.2f}, {row.bin_right:.2f}]<br>"
                f"Rows: {int(row.rows):,}<br>"
                f"Mean predicted: {row.mean_predicted_probability:.4f}<br>"
                f"Observed rate: {row.observed_event_rate:.4f}"
            )
            for row in ordered.itertuples(index=False)
        ]
        fig.add_trace(
            go.Scatter(
                x=ordered["mean_predicted_probability"],
                y=ordered["observed_event_rate"],
                mode="lines+markers",
                marker={"size": 8},
                line={"width": 2},
                name=label,
                text=hover_text,
                hovertemplate="%{text}<extra></extra>",
            )
        )

    fig.update_layout(
        title="Calibration Curve by Model and Stale-Book Scenario",
        template="plotly_white",
        width=1050,
        height=720,
        xaxis_title="Mean predicted probability",
        yaxis_title="Observed event rate",
        legend_title="Series",
        hovermode="closest",
        margin={"l": 70, "r": 30, "t": 70, "b": 60},
    )
    fig.update_xaxes(range=[0, 1], tickformat=".0%")
    fig.update_yaxes(range=[0, 1], tickformat=".0%")
    fig.write_html(
        output_dir / "calibration_curve_plotly.html",
        include_plotlyjs=True,
        full_html=True,
    )


def write_analysis(
    output_dir: Path,
    input_path: Path,
    metrics: pd.DataFrame,
    stale_audit: pd.DataFrame,
    folds: list[Fold],
    feature_columns: list[str],
    manifest: pd.DataFrame,
) -> None:
    best = metrics.sort_values("pr_auc", ascending=False).head(1)
    best_text = "No model metrics were produced."
    if not best.empty:
        row = best.iloc[0]
        best_text = (
            f"Best aggregate PR-AUC was {row['pr_auc']:.6f} from "
            f"{row['model']} in the {row['scenario']} scenario."
        )

    missing = manifest.loc[manifest["availability"].ne("available"), "feature"].tolist()
    stale_summary = stale_audit[
        (stale_audit["model"] == "all") & (stale_audit["scope"] == "all_eligible_anchor_rows")
    ]

    lines = [
        "# Volatility Breakout Trading Gate Analysis",
        "",
        f"Input dataset: `{input_path}`",
        "",
        "Target alignment:",
        "- Feature row is minute `t`.",
        "- Target minute is `t+1`.",
        "- `q90_72_past` for the target excludes the target candle and is known at `t`.",
        "- Hazard training keeps only rows where target minute `t+1` is eligible: candles `t-2:t` are all below that target minute's trailing Q90.",
        "- The stale-book drop scenario removes only rows whose book was stale at anchor minute `t`; target-minute staleness is reported but not used for filtering.",
        "",
        f"Walk-forward folds used: {len(folds)}",
        f"Model feature count after all-missing removal: {len(feature_columns)}",
        "",
        best_text,
        "",
        "Metric files:",
        "- `metrics_comparison.csv`: aggregate test metrics by model and stale-book scenario.",
        "- `fold_metrics.csv`: per-fold test metrics.",
        "- `calibration_curve.csv`: binned calibration data.",
        "- `calibration_curve_plotly.html`: interactive Plotly calibration curve.",
        "- `stale_book_audit.csv`: anchor and target stale-book counts.",
        "- `<scenario>/test_predictions.csv`: calibrated test probabilities.",
        "- `<scenario>/lightgbm_feature_importance.csv`: average LightGBM importances.",
        "",
        "Stale-book summary:",
    ]
    if stale_summary.empty:
        lines.append("- No stale-book summary available.")
    else:
        for _, row in stale_summary.iterrows():
            lines.append(
                f"- {row['scenario']}: {int(row['rows'])} eligible rows, "
                f"{int(row['anchor_stale_rows'])} anchor-stale "
                f"({row['anchor_stale_rate']:.2%}), "
                f"{int(row['target_stale_rows'])} target-stale "
                f"({row['target_stale_rate']:.2%})."
            )
    if missing:
        lines.extend(["", "All-missing requested/engineered features:"])
        lines.extend(f"- `{name}`" for name in missing)
    else:
        lines.extend(["", "All requested engineered features were populated at least once."])
    lines.extend(
        [
            "",
            "Leakage controls:",
            "- No random split is used.",
            "- Calibration is fit only on each validation window.",
            "- Test windows are never used for training, early stopping, or calibration.",
            "- Existing future label columns in the source dataset are not used as model features.",
        ]
    )
    (output_dir / "performance_analysis.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", help="Input parquet or CSV. Defaults to processed parquet, then CSV.")
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR), help="Output directory.")
    parser.add_argument("--start", help="Optional inclusive start date/timestamp for filtering.")
    parser.add_argument("--end", help="Optional inclusive end date/timestamp for filtering.")
    parser.add_argument(
        "--timezone",
        default="UTC",
        help="Timezone for naive --start/--end values; offset-aware values override it.",
    )
    parser.add_argument("--train-days", type=int, default=30)
    parser.add_argument("--val-days", type=int, default=7)
    parser.add_argument("--test-days", type=int, default=7)
    parser.add_argument("--step-days", type=int, default=7)
    parser.add_argument(
        "--calibration",
        choices=("sigmoid", "isotonic"),
        default="sigmoid",
        help="Score calibration fitted on each validation window.",
    )
    parser.add_argument("--calibration-bins", type=int, default=10)
    parser.add_argument(
        "--plot-calibration",
        action="store_true",
        help="Also write calibration_curve.png. CSV calibration output is always written.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_path = resolve_input_path(args.input)
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    raw = filter_raw_by_time(read_input(input_path), args.start, args.end, args.timezone)
    full_df, feature_columns, manifest = build_feature_frame(raw)
    folds = make_walk_forward_folds(
        full_df,
        train_days=args.train_days,
        val_days=args.val_days,
        test_days=args.test_days,
        step_days=args.step_days,
    )
    if not folds:
        raise ValueError("No walk-forward folds could be created for this dataset.")

    write_csv_atomic(manifest, output_dir / "feature_manifest.csv")
    write_csv_atomic(
        manifest.loc[manifest["availability"].ne("available")],
        output_dir / "missing_requested_features.csv",
    )

    all_predictions: list[pd.DataFrame] = []
    all_fold_metrics: list[pd.DataFrame] = []
    all_importance: list[pd.DataFrame] = []
    for scenario in ("keep_stale", "drop_stale"):
        scenario_predictions, scenario_fold_metrics, scenario_importance = train_and_score_scenario(
            scenario=scenario,
            full_df=full_df,
            feature_columns=feature_columns,
            folds=folds,
            calibration_method=args.calibration,
            n_bins=args.calibration_bins,
            output_dir=output_dir,
        )
        all_predictions.append(scenario_predictions)
        all_fold_metrics.append(scenario_fold_metrics)
        all_importance.append(scenario_importance)

    predictions = pd.concat(all_predictions, ignore_index=True)
    fold_metrics = pd.concat(all_fold_metrics, ignore_index=True)
    feature_importance = pd.concat(all_importance, ignore_index=True)

    metrics = aggregate_metrics(predictions, args.calibration_bins)
    curve = calibration_curve_rows(predictions, args.calibration_bins)
    stale_audit = stale_book_audit(full_df, predictions)

    write_csv_atomic(predictions, output_dir / "all_test_predictions.csv")
    write_csv_atomic(fold_metrics, output_dir / "fold_metrics.csv")
    write_csv_atomic(feature_importance, output_dir / "lightgbm_feature_importance_by_fold.csv")
    write_csv_atomic(metrics, output_dir / "metrics_comparison.csv")
    write_csv_atomic(curve, output_dir / "calibration_curve.csv")
    write_csv_atomic(stale_audit, output_dir / "stale_book_audit.csv")
    write_calibration_plotly(curve, output_dir)
    if args.plot_calibration:
        write_calibration_plot(curve, output_dir)

    run_summary = {
        "input_path": str(input_path),
        "output_dir": str(output_dir),
        "rows_in_input": int(len(raw)),
        "rows_after_feature_engineering": int(len(full_df)),
        "start_filter": args.start,
        "end_filter": args.end,
        "timezone_for_naive_filters": args.timezone,
        "feature_count": int(len(feature_columns)),
        "fold_count": int(len(folds)),
        "folds": [
            {key: str(value) if isinstance(value, pd.Timestamp) else value for key, value in asdict(fold).items()}
            for fold in folds
        ],
        "calibration": args.calibration,
        "calibration_bins": args.calibration_bins,
        "target_positive_rate_eligible_keep_stale": float(
            scenario_frame(full_df, "keep_stale")["target"].astype(int).mean()
        ),
        "target_positive_rate_eligible_drop_stale": float(
            scenario_frame(full_df, "drop_stale")["target"].astype(int).mean()
        ),
    }
    (output_dir / "run_summary.json").write_text(
        json.dumps(run_summary, indent=2, sort_keys=True),
        encoding="utf-8",
    )

    write_analysis(
        output_dir=output_dir,
        input_path=input_path,
        metrics=metrics,
        stale_audit=stale_audit,
        folds=folds,
        feature_columns=feature_columns,
        manifest=manifest,
    )

    print(f"Wrote outputs to {output_dir}")
    print(metrics.to_string(index=False))


if __name__ == "__main__":
    main()
