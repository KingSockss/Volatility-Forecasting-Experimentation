from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import build_dataset


class TimestampTests(unittest.TestCase):
    def test_normalizes_milliseconds_and_microseconds(self) -> None:
        expected = pd.Timestamp("2026-03-01T00:00:00Z")
        values = pd.Series(
            [1772323200000, 1772323200000000, "2026-03-01 00:00:00"]
        )
        normalized = build_dataset.normalize_timestamp(values)
        self.assertEqual(normalized.iloc[0], expected)
        self.assertEqual(normalized.iloc[1], expected)
        self.assertEqual(normalized.iloc[2], expected)

    def test_timezone_aware_bounds_include_end_minute(self) -> None:
        start, end = build_dataset.utc_bounds(
            "2026-03-01T00:00:00-05:00",
            "2026-05-03T16:00:00-04:00",
            build_dataset.load_timezone("America/New_York"),
        )
        self.assertEqual(start, pd.Timestamp("2026-03-01T05:00:00Z"))
        self.assertEqual(end, pd.Timestamp("2026-05-03T20:01:00Z"))

    def test_date_only_bounds_preserve_full_day_behavior(self) -> None:
        start, end = build_dataset.utc_bounds(
            "2026-03-01",
            "2026-03-01",
            build_dataset.load_timezone("UTC"),
        )
        self.assertEqual(start, pd.Timestamp("2026-03-01T00:00:00Z"))
        self.assertEqual(end, pd.Timestamp("2026-03-02T00:00:00Z"))


class OutputTests(unittest.TestCase):
    def test_save_parquet_logs_formatted_row_count(self) -> None:
        frame = pd.DataFrame({"value": range(1234)})
        path = Path("output.parquet")
        with patch.object(pd.DataFrame, "to_parquet") as to_parquet:
            with patch.object(build_dataset.logging, "info") as log_info:
                build_dataset.save_parquet(frame, path)

        to_parquet.assert_called_once_with(
            path, index=False, engine="pyarrow", compression="zstd"
        )
        log_info.assert_called_once_with("Saved %s rows to %s", "1,234", path)


class FeatureTests(unittest.TestCase):
    def setUp(self) -> None:
        self.start = pd.Timestamp("2026-03-01T00:00:00Z")
        self.end = pd.Timestamp("2026-03-01T00:01:00Z")

    def test_agg_trade_side_and_minute_aggregation(self) -> None:
        rows = [
            "agg_trade_id,price,quantity,first_trade_id,last_trade_id,timestamp,is_buyer_maker",
            "1,100,2,1,1,1772323210000,false",
            "2,100,1,2,2,1772323220000,true",
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "agg.csv"
            path.write_text("\n".join(rows), encoding="utf-8")
            result = build_dataset.process_agg_trades(
                [path], self.start, self.end, chunk_size=1
            )

        record = result.iloc[0]
        self.assertEqual(record["trade_count"], 2)
        self.assertEqual(record["total_qty"], 3)
        self.assertEqual(record["quote_volume"], 300)
        self.assertEqual(record["buy_qty"], 2)
        self.assertEqual(record["sell_qty"], 1)
        self.assertEqual(record["signed_qty"], 1)
        self.assertAlmostEqual(record["trade_imbalance"], 1 / 3)
        self.assertEqual(record["max_trade_size"], 2)

    def test_book_depth_pivots_bid_and_ask_buckets(self) -> None:
        rows = ["timestamp,percentage,depth,notional"]
        for percentage in range(1, 6):
            rows.append(f"1772323210000,-{percentage},{10 + percentage},{100 + percentage}")
            rows.append(f"1772323210000,{percentage},{20 + percentage},{200 + percentage}")

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "depth.csv"
            path.write_text("\n".join(rows), encoding="utf-8")
            result = build_dataset.process_book_depth(
                [path], self.start, self.end, chunk_size=100
            )

        record = result.iloc[0]
        self.assertEqual(record["bid_depth_pct_1"], 11)
        self.assertEqual(record["ask_depth_pct_1"], 21)
        self.assertAlmostEqual(record["depth_imbalance_pct_1"], -10 / 32)

    def test_future_realized_volatility_uses_next_five_returns(self) -> None:
        minutes = pd.date_range("2026-01-01", periods=12, freq="min", tz="UTC")
        returns = np.array([0.0] + [0.01] * 11)
        closes = 100 * np.exp(np.cumsum(returns))
        klines = pd.DataFrame(
            {"minute": minutes, "futures_close": closes}
        )
        labeled = build_dataset.add_labels(klines)
        self.assertAlmostEqual(labeled.loc[0, "future_rv_5m"], np.sqrt(5 * 0.01**2))
        self.assertTrue(pd.isna(labeled.loc[7, "future_rv_5m"]))

    def test_depth_age_is_measured_at_minute_close(self) -> None:
        base = pd.DataFrame(
            {
                "minute": [self.start],
                "futures_close": [100.0],
                "future_rv_5m": [0.01],
                "volatility_threshold_30d_99": [0.005],
                "jump_label": pd.Series([True], dtype="boolean"),
            }
        )
        depth = pd.DataFrame(
            {
                "minute": [self.start],
                "book_depth_snapshot_time": [self.start + pd.Timedelta(seconds=47)],
                "bid_depth_pct_1": [10.0],
            }
        )
        empty = pd.DataFrame()
        merged = build_dataset.merge_features(
            base,
            empty,
            depth,
            empty,
            empty,
            empty,
            empty,
            self.start,
            self.end,
            10,
        )
        self.assertEqual(merged.loc[0, "book_depth_age_seconds"], 13)

    def test_funding_archive_header_aliases(self) -> None:
        rows = [
            "calc_time,funding_interval_hours,last_funding_rate",
            "1772323200005,8,-0.00000688",
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "funding.csv"
            path.write_text("\n".join(rows), encoding="utf-8")
            result = build_dataset.process_funding_rates(
                [path], self.start, self.end, chunk_size=100
            )
        self.assertEqual(len(result), 1)
        self.assertEqual(result.loc[0, "funding_interval_hours"], 8)
        self.assertAlmostEqual(result.loc[0, "funding_rate"], -0.00000688)

    def test_futures_kline_header_aliases(self) -> None:
        rows = [
            "open_time,open,high,low,close,volume,close_time,quote_volume,count,"
            "taker_buy_volume,taker_buy_quote_volume,ignore",
            "1772323200000,100,101,99,100.5,10,1772323259999,1005,20,6,603,0",
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "klines.csv"
            path.write_text("\n".join(rows), encoding="utf-8")
            result = build_dataset.process_klines(
                [path], "futures", self.start, self.end, chunk_size=100
            )
        self.assertEqual(result.loc[0, "futures_trade_count"], 20)
        self.assertEqual(result.loc[0, "futures_taker_buy_base_volume"], 6)


if __name__ == "__main__":
    unittest.main()
