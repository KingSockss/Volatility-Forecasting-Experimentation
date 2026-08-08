#!/usr/bin/env python3
"""Build stacked Plotly dashboards for the BTCUSDT volatility dataset."""

from __future__ import annotations

import argparse
from pathlib import Path
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET = PROJECT_ROOT / "data" / "processed" / "btcusdt_futures_vol_jump_dataset.parquet"
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent


TRADE_FLOW_PANELS = [
    ("BTC Price", [("futures_close", "BTC futures close")]),
    ("Log Returns", [("log_return_1m", "log_return_1m")]),
    ("Quote Volume", [("quote_volume", "quote_volume")]),
    ("Trade Count", [("trade_count", "trade_count")]),
    ("Total Quantity", [("total_qty", "total_qty")]),
    ("Buy Quantity", [("buy_qty", "buy_qty")]),
    ("Sell Quantity", [("sell_qty", "sell_qty")]),
    ("Signed Quantity", [("signed_qty", "signed_qty")]),
    ("Trade Imbalance", [("trade_imbalance", "trade_imbalance")]),
    ("Max Trade Size", [("max_trade_size", "max_trade_size")]),
]


BOOK_DEPTH_PANELS = [
    ("BTC Price", [("futures_close", "BTC futures close")]),
    ("Log Returns", [("log_return_1m", "log_return_1m")]),
    ("Bid Depth Pct", [(f"bid_depth_pct_{pct}", f"bid_depth_pct_{pct}") for pct in range(1, 6)]),
    ("Ask Depth Pct", [(f"ask_depth_pct_{pct}", f"ask_depth_pct_{pct}") for pct in range(1, 6)]),
    ("Bid Notional Pct", [(f"bid_notional_pct_{pct}", f"bid_notional_pct_{pct}") for pct in range(1, 6)]),
    ("Ask Notional Pct", [(f"ask_notional_pct_{pct}", f"ask_notional_pct_{pct}") for pct in range(1, 6)]),
    ("Depth Imbalance", [(f"depth_imbalance_pct_{pct}", f"depth_imbalance_pct_{pct}") for pct in range(1, 6)]),
    ("Notional Imbalance", [(f"notional_imbalance_pct_{pct}", f"notional_imbalance_pct_{pct}") for pct in range(1, 6)]),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate stacked dark-mode Plotly HTML dashboards from the processed BTCUSDT dataset."
    )
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET, help="Processed Parquet dataset path.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="Directory for HTML outputs.")
    parser.add_argument("--start", help="Optional inclusive start date/timestamp for filtering.")
    parser.add_argument("--end", help="Optional inclusive end date/timestamp for filtering.")
    parser.add_argument(
        "--timezone",
        default="UTC",
        help="Timezone for naive --start/--end values; offset-aware values override it.",
    )
    return parser.parse_args()


def parse_timestamp(value: str, timezone_name: str, *, is_end: bool = False) -> pd.Timestamp:
    try:
        default_timezone = ZoneInfo(timezone_name)
    except ZoneInfoNotFoundError as exc:
        raise ValueError(f"Unknown timezone: {timezone_name}") from exc
    timestamp = pd.Timestamp(value)
    date_only = len(value.strip()) == 10 and value.strip()[4] == "-" and value.strip()[7] == "-"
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


def load_dataset(path: Path, start: str | None, end: str | None, timezone_name: str) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    frame = pd.read_parquet(path)
    if "minute" not in frame.columns:
        raise ValueError("Dataset must contain a 'minute' column.")

    frame = frame.copy()
    frame["minute"] = pd.to_datetime(frame["minute"], utc=True)
    frame = frame.sort_values("minute").drop_duplicates("minute", keep="last")
    if start:
        frame = frame.loc[frame["minute"] >= parse_timestamp(start, timezone_name)]
    if end:
        frame = frame.loc[frame["minute"] < parse_timestamp(end, timezone_name, is_end=True)]
    if frame.empty:
        raise ValueError("No rows remain after applying the requested date filters.")
    return frame


def validate_columns(frame: pd.DataFrame, panels: list[tuple[str, list[tuple[str, str]]]]) -> None:
    required = [column for _, traces in panels for column, _ in traces]
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {', '.join(missing)}")


def add_zero_line(fig: go.Figure, row: int, column: int = 1) -> None:
    fig.add_hline(y=0, row=row, col=column, line_width=1, line_dash="dot", line_color="#6b7280")


def build_stacked_figure(
    frame: pd.DataFrame,
    panels: list[tuple[str, list[tuple[str, str]]]],
    title: str,
) -> go.Figure:
    validate_columns(frame, panels)
    row_heights = [1.25 if idx == 0 else 1 for idx in range(len(panels))]

    fig = make_subplots(
        rows=len(panels),
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.018,
        subplot_titles=[panel_title for panel_title, _ in panels],
        row_heights=row_heights,
    )

    x_values = frame["minute"]
    for row, (panel_title, traces) in enumerate(panels, start=1):
        for column_name, trace_name in traces:
            fig.add_trace(
                go.Scattergl(
                    x=x_values,
                    y=frame[column_name],
                    mode="lines",
                    name=trace_name,
                    line={"width": 1},
                    hovertemplate="%{x|%Y-%m-%d %H:%M UTC}<br>%{y}<extra>" + trace_name + "</extra>",
                ),
                row=row,
                col=1,
            )
        if "Return" in panel_title or "Imbalance" in panel_title or "Signed" in panel_title:
            add_zero_line(fig, row)

    fig.update_layout(
        template="plotly_dark",
        title={
            "text": title,
            "x": 0.01,
            "xanchor": "left",
        },
        height=max(360, 235 * len(panels)),
        hovermode="x unified",
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.01,
            "xanchor": "right",
            "x": 1,
        },
        margin={"l": 72, "r": 32, "t": 112, "b": 48},
    )
    fig.update_xaxes(title_text="UTC minute", row=len(panels), col=1)
    fig.update_xaxes(showspikes=True, spikemode="across", spikesnap="cursor", spikecolor="#9ca3af")
    fig.update_yaxes(rangemode="normal", automargin=True)
    return fig


def write_dashboard(fig: go.Figure, output_path: Path) -> None:
    fig.write_html(
        output_path,
        include_plotlyjs="cdn",
        full_html=True,
        config={
            "displaylogo": False,
            "responsive": True,
            "scrollZoom": True,
            "modeBarButtonsToRemove": ["lasso2d", "select2d"],
        },
    )


def main() -> None:
    args = parse_args()
    dataset_path = args.dataset.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    frame = load_dataset(dataset_path, args.start, args.end, args.timezone)

    trade_flow_fig = build_stacked_figure(
        frame,
        TRADE_FLOW_PANELS,
        "BTCUSDT Futures Price and AggTrade Flow",
    )
    book_depth_fig = build_stacked_figure(
        frame,
        BOOK_DEPTH_PANELS,
        "BTCUSDT Futures Price and Book-Depth Features",
    )

    trade_flow_path = output_dir / "btc_trade_flow_dashboard.html"
    book_depth_path = output_dir / "btc_book_depth_dashboard.html"
    write_dashboard(trade_flow_fig, trade_flow_path)
    write_dashboard(book_depth_fig, book_depth_path)

    print(f"Wrote {trade_flow_path}")
    print(f"Wrote {book_depth_path}")
    print(f"Rows plotted: {len(frame):,}")
    print(f"UTC range: {frame['minute'].min()} to {frame['minute'].max()}")


if __name__ == "__main__":
    main()
