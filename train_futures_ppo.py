"""Train an experimental PPO from the sampled futures Google Sheet or an exported CSV."""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import gspread

from crude_tick_env import CrudeTradingEnv, TradingRewardConfig
from crude_tick_policy import (
    FEATURE_NAMES_V2,
    RollingFeatureScaler,
    SIDE_NAMES,
    futures_v2_engine_config,
    load_futures_v2_config,
    market_context_vector,
    map_action,
)
from ppo_futures_sheet import (
    HEADERS,
    V2_HEADERS,
    V2_WORKSHEET_TITLE,
    WORKSHEET_TITLE,
)

IST = ZoneInfo("Asia/Kolkata")
MIN_DAYS = 10
MIN_EPISODE_SAMPLES = 121
MAX_EPISODE_SAMPLES = 360


def load_sheet_rows(
    schema_version: str = "auto",
    lookback_days: int | None = None,
    config_path: Path | None = None,
) -> list[dict[str, str]]:
    """Prefer trainable v2 data; auto mode preserves the legacy fallback."""
    from sheets_logger import get_gspread_client

    if schema_version not in {"auto", "legacy", "v2"}:
        raise ValueError("schema_version must be auto, legacy or v2")
    book = get_gspread_client().open("Crude_Algo_Trade_Logs")

    def read(title: str, expected: list[str], *, allow_empty: bool) -> list[dict[str, str]] | None:
        try:
            worksheet = book.worksheet(title)
        except gspread.exceptions.WorksheetNotFound:
            return None
        values = worksheet.get_all_values()
        if not values:
            return None if allow_empty else []
        if values[0] != expected:
            raise ValueError(f"{title} is missing the expected headers")
        return [
            dict(zip(expected, (list(row) + [""] * len(expected))[:len(expected)]))
            for row in values[1:]
            if any(str(cell).strip() for cell in row)
        ]

    if schema_version in {"auto", "v2"}:
        rows = read(V2_WORKSHEET_TITLE, V2_HEADERS, allow_empty=schema_version == "auto")
        if rows:
            if schema_version == "v2":
                return rows
            lookback = (
                load_futures_v2_config(config_path)["training"]["lookback_days"]
                if lookback_days is None
                else lookback_days
            )
            recent = _recent_rows(rows, lookback)
            episodes, _ = build_episodes(recent, config_path=config_path)
            if len({episode[0] for episode in episodes}) >= MIN_DAYS:
                return rows
        if schema_version == "v2":
            raise ValueError(f"{V2_WORKSHEET_TITLE} has no recorded samples")
    rows = read(WORKSHEET_TITLE, HEADERS, allow_empty=False)
    if rows is None:
        raise ValueError(f"{WORKSHEET_TITLE} was not found")
    if not rows:
        raise ValueError(f"{WORKSHEET_TITLE} has no recorded samples")
    return rows


def load_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames not in (HEADERS, V2_HEADERS):
            raise ValueError(f"CSV headers must be either {HEADERS} or {V2_HEADERS}")
        return list(reader)


def _row_field(row: dict[str, str], name: str) -> str | None:
    key = re.sub(r"[^a-z0-9]+", "", name.lower())
    return next(
        (
            str(value)
            for column, value in row.items()
            if re.sub(r"[^a-z0-9]+", "", str(column).lower()) == key
            and value is not None
        ),
        None,
    )


def _optional_number(row: dict[str, str], name: str, default: float) -> float:
    value = _row_field(row, name)
    if value is None or not value.strip():
        return default
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid {name} value {value!r}") from exc
    if not math.isfinite(number):
        raise ValueError(f"Invalid non-finite {name} value")
    return number


def _truth_field(row: dict[str, str], name: str) -> bool:
    value = _row_field(row, name)
    return bool(value and value.strip().lower() in {"1", "true", "yes", "y"})


def _recent_rows(rows: list[dict[str, str]], lookback_days: int) -> list[dict[str, str]]:
    if lookback_days < 1:
        raise ValueError("lookback_days must be a positive integer")
    timestamps = []
    for row in rows:
        try:
            timestamp = datetime.fromisoformat(row["Timestamp"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Invalid futures timestamp while applying lookback: {exc}") from exc
        if timestamp.tzinfo is None:
            raise ValueError("Futures timestamps must include a timezone")
        timestamps.append(timestamp.astimezone(IST))
    if not timestamps:
        return []
    cutoff = max(timestamps).date() - timedelta(days=lookback_days - 1)
    return [
        row for row, timestamp in zip(rows, timestamps)
        if timestamp.date() >= cutoff
    ]


def build_episodes(
    rows: list[dict[str, str]],
    *,
    include_scaler_snapshots: bool = False,
    config_path: Path | None = None,
) -> tuple[list[tuple[str, np.ndarray, np.ndarray, np.ndarray]], dict[str, Any]] | tuple[
    list[tuple[str, np.ndarray, np.ndarray, np.ndarray]], dict[str, Any], dict[str, dict[str, Any]]
]:
    """Split at dates, sessions, tokens, invalid samples, long gaps and one-hour boundaries."""
    saved_config = load_futures_v2_config(config_path)
    scaler = RollingFeatureScaler(**saved_config["scaler"])
    max_gap_seconds = float(saved_config["sampling"]["max_feed_gap_seconds"])
    parsed = []
    counts: Counter[str] = Counter()
    for row in rows:
        try:
            timestamp = datetime.fromisoformat(row["Timestamp"])
            if timestamp.tzinfo is None:
                raise ValueError("timezone missing")
            timestamp = timestamp.astimezone(IST)
            close_value = _row_field(row, "Close")
            price = float(close_value if close_value and close_value.strip() else row["Price"])
            token, session = row["Token"].strip(), row["Session ID"].strip()
            if not math.isfinite(price) or price <= 0 or not token or not session:
                raise ValueError("invalid price, token or session")
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Invalid futures sample: {exc}") from exc
        try:
            atr = float(row.get("ATR", ""))
            if not math.isfinite(atr) or atr <= 0:
                raise ValueError("invalid ATR")
        except (TypeError, ValueError):
            atr = None
            counts["atr_not_ready"] += 1
        open_price = _optional_number(row, "Open", price)
        high = _optional_number(row, "High", price)
        low = _optional_number(row, "Low", price)
        volume = _optional_number(row, "Volume", 0.0)
        oi = _optional_number(row, "OI", 0.0)
        oi_change = _optional_number(row, "OI_change", 0.0)
        if volume < 0 or oi < 0:
            raise ValueError("Volume and OI must be non-negative")
        if high < max(open_price, low, price) or low > min(open_price, high, price):
            raise ValueError(f"Inconsistent OHLC values at {timestamp.isoformat()}")
        has_v2_features = all(
            bool((_row_field(row, field) or "").strip())
            for field in ("Open", "High", "Low", "Close", "Volume", "OI", "OI_change")
        )
        counts["v2_feature_rows" if has_v2_features else "legacy_fallback_rows"] += 1
        is_gap = _truth_field(row, "Gap Flag")
        is_jump = _truth_field(row, "Jump Flag")
        if is_gap:
            counts["gap_rows_skipped"] += 1
        if is_jump:
            counts["jump_rows_skipped"] += 1
        parsed.append(
            (
                timestamp, price, atr, token, session, open_price, high, low,
                volume, oi, oi_change, is_gap, is_jump,
            )
        )
    parsed.sort(key=lambda item: item[0])

    episodes: list[tuple[str, np.ndarray, np.ndarray, np.ndarray]] = []
    segment: list[tuple] = []
    scaler_snapshots: dict[str, dict[str, Any]] = {}

    def finish() -> None:
        if len(segment) >= MIN_EPISODE_SAMPLES:
            episodes.append((
                segment[0][0].date().isoformat(),
                np.asarray([sample[1] for sample in segment], dtype=float),
                np.asarray([sample[2] for sample in segment], dtype=float),
                np.asarray([sample[13] for sample in segment], dtype=np.float32),
            ))
        elif segment:
            counts["short_segments"] += 1
        segment.clear()

    previous = None
    for sample in parsed:
        if previous is not None and sample[0] == previous[0]:
            if sample[:5] + sample[5:] == previous[:5] + previous[5:]:
                counts["duplicates"] += 1
                continue
            raise ValueError(f"Conflicting samples at {sample[0].isoformat()}")
        if sample[2] is None or sample[11] or sample[12]:
            finish()
        else:
            context_raw = market_context_vector(
                open_price=sample[5],
                high=sample[6],
                low=sample[7],
                close=sample[1],
                atr=sample[2],
                volume=sample[8],
                oi=sample[9],
                oi_change=sample[10],
            )
            context = scaler.transform_then_update(context_raw)
            scaler_snapshots[sample[0].date().isoformat()] = scaler.state_dict()
            if segment:
                last = segment[-1]
                if (
                    sample[0].date() != last[0].date()
                    or sample[3:5] != last[3:5]
                    or (sample[0] - last[0]).total_seconds() > max_gap_seconds
                    or len(segment) >= MAX_EPISODE_SAMPLES
                ):
                    finish()
            segment.append((*sample, context))
        previous = sample
    finish()
    counts["input_rows"] = len(rows)
    counts["episodes"] = len(episodes)
    if include_scaler_snapshots:
        return episodes, dict(counts), scaler_snapshots
    return episodes, dict(counts)


def split_days(episodes: list[tuple[str, np.ndarray, np.ndarray, np.ndarray]], holdout_fraction: float):
    if not 0 < holdout_fraction < 1:
        raise ValueError("holdout fraction must be between 0 and 1")
    days = sorted({episode[0] for episode in episodes})
    if len(days) < MIN_DAYS:
        raise ValueError(f"Need at least {MIN_DAYS} distinct usable trading days; found {len(days)}")
    split = int(len(days) * (1 - holdout_fraction))
    if split < 1 or split >= len(days):
        raise ValueError("holdout fraction leaves an empty training or holdout period")
    train_days, holdout_days = days[:split], days[split:]
    train = [tuple(episode[1:]) for episode in episodes if episode[0] in train_days]
    holdout = [tuple(episode[1:]) for episode in episodes if episode[0] in holdout_days]
    return train, holdout, train_days, holdout_days


def evaluate(model: Any, env: CrudeTradingEnv) -> dict[str, Any]:
    intents: Counter[str] = Counter()
    exit_reasons: Counter[str] = Counter()
    entry_count = 0
    side_metrics = {
        side: {"trades": 0, "wins": 0, "net_r": 0.0, "net_points": 0.0}
        for side in ("LONG", "SHORT")
    }
    equity, peak, max_drawdown = 0.0, 0.0, 0.0
    for index in range(len(env.episodes)):
        obs, _ = env.reset(options={"episode_index": index})
        done = False
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            intents[SIDE_NAMES[map_action(action)[0]]] += 1
            obs, _, done, _, info = env.step(action)
            for event in info["events"]:
                if event["type"] == "entry":
                    entry_count += 1
                    continue
                if event["type"] == "exit":
                    exit_reasons[event["reason"]] += 1
                    side = side_metrics[event["side"]]
                    side["trades"] += 1
                    side["wins"] += int(event["pnl_points"] > 0)
                    side["net_r"] += float(event["pnl_r"])
                    side["net_points"] += float(event["pnl_points"])
                    equity += float(event["pnl_points"])
                    peak = max(peak, equity)
                    max_drawdown = max(max_drawdown, peak - equity)
    total_ticks = sum(intents.values())
    return {
        "intents": dict(intents),
        "total_ticks": total_ticks,
        "flat_intent_rate": intents["FLAT"] / total_ticks,
        "entry_count": entry_count,
        "sides": side_metrics,
        "exit_reasons": dict(exit_reasons),
        "max_drawdown_points": max_drawdown,
    }


def run(
    rows: list[dict[str, str]], model_path: Path, timesteps: int, seed: int,
    holdout_fraction: float, *, lock_until_sl_tp: bool = False,
    loss_multiplier: float | None = None, premature_exit_penalty: float | None = None,
    take_profit_bonus: float | None = None, idle_reward: float | None = None,
    baseline_model_path: Path | None = None,
    ema_trend_filter: bool = False,
    ema_min_sep_atr: float = 0.5,
    lookback_days: int = 30,
    config_path: Path | None = None,
) -> dict[str, Any]:
    if timesteps <= 0:
        raise ValueError("total timesteps must be positive")
    if model_path.suffix:
        raise ValueError("--model-path must be a filename without an extension")
    saved_config = load_futures_v2_config(config_path)
    if lookback_days < 1:
        raise ValueError("lookback_days must be a positive integer")
    rows = _recent_rows(rows, lookback_days)
    output = model_path.with_suffix(".zip")
    report_path = model_path.with_name(model_path.name + "_holdout_report.json")
    scaler_path = model_path.with_name(model_path.name + "_scaler.json")
    metadata_path = model_path.with_name(model_path.name + "_metadata.json")
    config_output_path = model_path.with_name(model_path.name + "_config.json")
    if any(
        path.exists()
        for path in (output, report_path, scaler_path, metadata_path, config_output_path)
    ):
        raise FileExistsError("Output already exists; choose a new --model-path")
    episodes, counts, scaler_snapshots = build_episodes(
        rows, include_scaler_snapshots=True, config_path=config_path
    )
    train, holdout, train_days, holdout_days = split_days(episodes, holdout_fraction)
    train_end_day = max(train_days)
    scaler_day = max(
        (day for day in scaler_snapshots if day <= train_end_day),
        default=None,
    )
    if scaler_day is None:
        raise ValueError("No usable past-only scaler state exists for the training period")
    scaler_state = scaler_snapshots[scaler_day]
    from stable_baselines3 import PPO

    engine_config = futures_v2_engine_config(config_path)
    reward_values = dict(saved_config["reward"])
    for name, override in (
        ("loss_multiplier", loss_multiplier),
        ("premature_exit_penalty", premature_exit_penalty),
        ("take_profit_bonus", take_profit_bonus),
        ("idle_reward", idle_reward),
    ):
        if override is not None:
            reward_values[name] = override
    reward_config = TradingRewardConfig(**reward_values)
    train_env = CrudeTradingEnv(
        train, engine_config=engine_config, reward_config=reward_config,
        warmup_ticks=100, lock_until_sl_tp=lock_until_sl_tp,
        ema_trend_filter=ema_trend_filter,
        ema_min_sep_atr=ema_min_sep_atr,
        observation_version="v2",
    )
    holdout_env = CrudeTradingEnv(
        holdout, engine_config=engine_config, reward_config=reward_config,
        warmup_ticks=100, lock_until_sl_tp=lock_until_sl_tp,
        ema_trend_filter=ema_trend_filter,
        ema_min_sep_atr=ema_min_sep_atr,
        observation_version="v2",
    )
    model = PPO("MlpPolicy", train_env, verbose=1, seed=seed, n_steps=256, batch_size=64)
    model.learn(total_timesteps=timesteps)
    metrics = evaluate(model, holdout_env)
    baseline_comparison = None
    if baseline_model_path is not None:
        baseline_model = PPO.load(str(baseline_model_path))
        baseline_comparison = {
            "model": str(baseline_model_path),
            "metrics": evaluate(baseline_model, holdout_env),
        }
    report = {
        "input": counts,
        "input_feature_schema": (
            "v2" if counts.get("legacy_fallback_rows", 0) == 0 else
            "legacy_fallback" if counts.get("v2_feature_rows", 0) == 0 else "mixed"
        ),
        "train_days": train_days,
        "holdout_days": holdout_days,
        "lookback_days": lookback_days,
        "scaler_fit_end_day": scaler_day,
        "train_episodes": len(train),
        "holdout_episodes": len(holdout),
        "timesteps": timesteps,
        "actual_timesteps": int(model.num_timesteps),
        "seed": seed,
        "config_schema_version": saved_config["schema_version"],
        "config_file": config_output_path.name,
        "model_directory": saved_config["model_directory"],
        "observation_version": "v2",
        "observation_features": list(FEATURE_NAMES_V2)
        + (["pending_reversal_fraction"] if engine_config.confirmed_reversal_exit else []),
        "cost_points": engine_config.cost_points,
        "slippage_points_per_fill": engine_config.slippage_points,
        "scaler": {
            "path": str(scaler_path),
            "window_size": scaler_state["window_size"],
            "min_samples": scaler_state["min_samples"],
            "past_only": True,
        },
        "action_ranges": {
            "sl_atr": list(engine_config.sl_atr_bounds),
            "target_rr": list(engine_config.tp_rr_bounds),
            "trailing_gap_r": list(engine_config.trailing_gap_r_bounds),
        },
        "policy_exit": (
            "disabled" if lock_until_sl_tp else
            "two_consecutive_opposite_signals_with_opposite_momentum"
            if engine_config.reversal_confirmation_count == 2 else
            f"{engine_config.reversal_confirmation_count}_consecutive_opposite_signals_with_opposite_momentum"
        ),
        "reversal_confirmation_count": engine_config.reversal_confirmation_count,
        "lock_until_sl_tp": lock_until_sl_tp,
        "ema_trend_filter": ema_trend_filter,
        "ema_min_sep_atr": ema_min_sep_atr,
        "flat_and_entry_rewards": {
            "idle_reward": reward_config.idle_reward,
            "idle_penalty": reward_config.idle_penalty,
            "entry_cost_penalty": reward_config.entry_cost_penalty,
        },
        "reward_shaping": {
            "loss_multiplier": reward_config.loss_multiplier,
            "premature_exit_penalty": reward_config.premature_exit_penalty,
            "take_profit_bonus": reward_config.take_profit_bonus,
            "profit_lock_bonus": reward_config.profit_lock_bonus,
            "target_rr": reward_config.target_rr,
        },
        "sampling": saved_config["sampling"],
        "metrics": metrics,
        "limitations": [
            "Experimental sampled futures replay; no intrainterval stop fills.",
            "Per-episode resets and no daily loss/trade limits.",
            "Not validated for live or paper deployment.",
        ],
    }
    if baseline_comparison is not None:
        report["baseline_comparison"] = baseline_comparison
    model_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(model_path))
    scaler_path.write_text(json.dumps(scaler_state, indent=2), encoding="utf-8")
    config_output_path.write_text(json.dumps(saved_config, indent=2), encoding="utf-8")
    metadata_path.write_text(
        json.dumps(
            {
                "schema_version": 2,
                "observation_version": "v2",
                "observation_features": report["observation_features"],
                "scaler_file": scaler_path.name,
                "config_file": config_output_path.name,
                "training_report": report_path.name,
                "reversal_confirmation_count": engine_config.reversal_confirmation_count,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--sheet", action="store_true", help="read v2 samples, falling back to legacy")
    source.add_argument("--csv", type=Path, help="exported v1 or v2 futures-sample CSV")
    parser.add_argument("--schema-version", choices=("auto", "legacy", "v2"), default="auto")
    parser.add_argument("--config", type=Path, help="versioned v2 experiment config")
    parser.add_argument("--model-path", type=Path, help="new experimental output path; existing files are not overwritten")
    parser.add_argument("--total-timesteps", type=int, default=100_000)
    parser.add_argument(
        "--holdout-fraction", type=float,
        help="chronological holdout fraction (defaults to the selected config)",
    )
    parser.add_argument(
        "--lookback-days", type=int,
        help="use the latest N calendar days relative to the newest sample (defaults to config)",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lock-until-sl-tp", action="store_true", help="ignore opposite signals while in a position")
    parser.add_argument("--ema-trend-filter", action="store_true", help="gate new entries by 90- and 300-tick EMA alignment")
    parser.add_argument("--ema-min-sep-atr", type=float, default=0.5, help="minimum EMA separation in ATR units when the filter is enabled")
    parser.add_argument("--loss-multiplier", type=float)
    parser.add_argument("--premature-exit-penalty", type=float, help="penalty for policy exits in R")
    parser.add_argument("--take-profit-bonus", type=float, help="bonus for take-profit exits in R")
    parser.add_argument("--idle-reward", type=float, help="per-tick reward for staying flat")
    parser.add_argument("--baseline-model-path", type=Path, help="optional existing model to evaluate on the same holdout split")
    args = parser.parse_args()
    saved_config = load_futures_v2_config(args.config)
    holdout_fraction = (
        saved_config["training"]["holdout_fraction"]
        if args.holdout_fraction is None
        else args.holdout_fraction
    )
    lookback_days = (
        saved_config["training"]["lookback_days"]
        if args.lookback_days is None
        else args.lookback_days
    )
    rows = (
        load_sheet_rows(args.schema_version, lookback_days, args.config)
        if args.sheet
        else load_csv_rows(args.csv)
    )
    model_path = args.model_path or (
        Path(__file__).resolve().parent
        / saved_config["model_directory"]
        / "futures_ppo_v2_candidate"
    )
    report = run(
        rows, model_path, args.total_timesteps, args.seed, holdout_fraction,
        lock_until_sl_tp=args.lock_until_sl_tp, loss_multiplier=args.loss_multiplier,
        premature_exit_penalty=args.premature_exit_penalty, take_profit_bonus=args.take_profit_bonus,
        idle_reward=args.idle_reward, baseline_model_path=args.baseline_model_path,
        ema_trend_filter=args.ema_trend_filter,
        ema_min_sep_atr=args.ema_min_sep_atr,
        lookback_days=lookback_days,
        config_path=args.config,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
