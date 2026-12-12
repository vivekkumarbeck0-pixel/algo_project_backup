"""Independent PPO futures paper-trading runner for crude oil.

Runs beside the rule-based engine but shares no state with it: it never imports
the order manager or Sheet 1 loggers and never places broker orders. PPO
signals, fills, and realized PnL all use crude futures prices. Completed
trades go to the separate ``PPO_Paper_Trades`` Google Sheet tab. Local event
files are disabled by default and can be enabled with ``--local-logs``. Each
trade is charged a fixed Rs 50.

    python crude_ppo_paper_runner.py --source csv --ticks ticks.csv
    python crude_ppo_paper_runner.py --source angel --token <MCX token>
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import os
import queue
import threading
import time
from dataclasses import dataclass, replace
from datetime import datetime, time as dt_time, timedelta
from pathlib import Path
from typing import Any, Callable, Iterator
from zoneinfo import ZoneInfo

import numpy as np
from ppo_futures_sheet import (
    FuturesTickRecorder,
    MoveSampleTrigger,
    SAMPLE_SECONDS as FUTURES_SAMPLE_SECONDS,
)

from crude_tick_policy import (
    FLAT,
    FEATURE_NAMES_V2,
    OBSERVATION_SIZE,
    OBSERVATION_SIZE_V2,
    EngineConfig,
    RollingFeatureScaler,
    TickFeatureBuilder,
    TradeEngine,
    engine_config_from_futures_v2_config,
    load_futures_v2_config,
    market_context_vector,
    map_action,
)

IST = ZoneInfo("Asia/Kolkata")
LOG_DIR = Path(__file__).resolve().parent / "ppo_shadow_logs"
logger = logging.getLogger("crude_ppo_paper")
heartbeat_logger = logging.getLogger("crude_option_buyer.ppo_paper")
MODEL_PATH_ENV = "PPO_MODEL_PATH"
POLICY_SAMPLE_SECONDS = FUTURES_SAMPLE_SECONDS
EMA_FAST_PERIOD = 90
EMA_SLOW_PERIOD = 300
EMA_MIN_SEP_ATR = 0.0


POINT_VALUE_INR = 100.0  # Rs 50 friction == 0.5 crude points
CHARGES_INR_PER_TRADE = 50.0
SYMBOL = "CRUDEOIL"


@dataclass(frozen=True)
class MarketTick:
    timestamp: datetime
    price: float
    volume: float | None = None
    oi: float | None = None
    volume_is_cumulative: bool = False

    def __iter__(self):
        yield self.timestamp
        yield self.price

    def __getitem__(self, index: int):
        return (self.timestamp, self.price)[index]


class PpoSheetSink:
    """Sends completed PPO trades to the dedicated PPO sheet tab without blocking ticks."""

    def __init__(self, log_fn: Callable[[dict[str, Any]], Any] | None = None):
        if log_fn is None:
            from sheets_logger import log_ppo_trade as log_fn
        self._log_fn = log_fn
        self._queue: queue.Queue = queue.Queue()
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

    def _worker(self) -> None:
        while True:
            row = self._queue.get()
            try:
                if row is None:
                    return
                self._log_fn(row)
            except Exception:
                logger.exception("PPO sheet logging failed")
            finally:
                self._queue.task_done()

    def submit(self, row: dict[str, Any]) -> None:
        self._queue.put(row)

    def close(self) -> None:
        self._queue.put(None)
        self._thread.join(timeout=60)


class ShadowLogWriter:
    """Track paper-trade results and optionally persist local event logs."""

    def __init__(
        self,
        directory: Path = LOG_DIR,
        sheet_sink: PpoSheetSink | None = None,
        *,
        local_logging: bool = False,
    ):
        self.sheet_sink = sheet_sink
        self.directory = Path(directory)
        self.local_logging = local_logging
        if self.local_logging:
            self.directory.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self.trades = 0
        self.wins = 0
        self.pnl_points = 0.0
        self.net_pnl_inr = 0.0
        self.pnl_r = 0.0
        self.gross_win = 0.0
        self.gross_loss = 0.0
        self.peak = 0.0
        self.max_drawdown = 0.0

    def log(self, event: dict[str, Any]) -> None:
        with self._lock:
            if self.local_logging:
                stamp = event.get("timestamp") or datetime.now(IST).isoformat()
                record = {"timestamp": stamp, "mode": "PPO_PAPER", **event}
                path = self.directory / f"ppo_paper_events_{stamp[:10]}.jsonl"
                with path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(record, default=float) + "\n")
            if event.get("type") == "exit":
                self._record_exit(event)
                if self.sheet_sink is not None:
                    self.sheet_sink.submit(self._sheet_row(event))

    @staticmethod
    def _sheet_row(event: dict[str, Any]) -> dict[str, Any]:
        return {
            "Entry Timestamp": event.get("entry_timestamp", ""),
            "Exit Timestamp": event["timestamp"],
            "Symbol": SYMBOL,
            "Action": event["side"],
            "Entry Price": round(event["entry_price"], 2),
            "Exit Price": round(event["exit_price"], 2),
            "Exit Reason": event["reason"],
            "Gross PnL": round(event["gross_pnl_inr"], 2),
            "Charges": round(event["charges_inr"], 2),
            "Net PnL": round(event["net_pnl_inr"], 2),
            "Gross PnL Points": round(event.get("gross_pnl_points", event["pnl_points"]), 3),
            "Stop Loss": round(event["stop_loss"], 2),
            "Take Profit": round(event["take_profit"], 2),
            "Trail Active": bool(event.get("trail_active")),
            "Hold Ticks": event.get("hold_ticks", ""),
            "Underlying Direction": event["side"],
            "Underlying Entry Price": round(event["entry_price"], 2),
            "Underlying Exit Price": round(event["signal_price"], 2),
            "Underlying Stop Loss": round(event["stop_loss"], 2),
            "Underlying Take Profit": round(event["take_profit"], 2),
            "Underlying PnL Points": round(event.get("net_pnl_points", event["pnl_points"]), 3),
            "Underlying PnL R": round(event["pnl_r"], 4),
        }

    def _record_exit(self, event: dict[str, Any]) -> None:
        pnl = float(event["pnl_points"])
        net_pnl_inr = float(event.get("net_pnl_inr", pnl * POINT_VALUE_INR))
        self.trades += 1
        self.wins += net_pnl_inr > 0
        self.pnl_points += pnl
        self.net_pnl_inr += net_pnl_inr
        self.pnl_r += float(event.get("underlying_pnl_r", event["pnl_r"]))
        self.gross_win += max(net_pnl_inr, 0.0)
        self.gross_loss += max(-net_pnl_inr, 0.0)
        self.peak = max(self.peak, self.net_pnl_inr)
        self.max_drawdown = max(self.max_drawdown, self.peak - self.net_pnl_inr)
        if self.local_logging:
            summary = {
                "trades": self.trades,
                "win_rate": self.wins / self.trades,
                "total_futures_pnl_points": self.pnl_points,
                "total_net_pnl_inr": self.net_pnl_inr,
                "total_futures_pnl_r": self.pnl_r,
                "futures_expectancy_r": self.pnl_r / self.trades,
                "net_profit_factor": (self.gross_win / self.gross_loss) if self.gross_loss else None,
                "max_drawdown_inr": self.max_drawdown,
                "updated": datetime.now(IST).isoformat(),
            }
            (self.directory / "ppo_paper_summary.json").write_text(
                json.dumps(summary, indent=2), encoding="utf-8"
            )


class BarAtr:
    """ATR(period) over fixed-time bars built from ticks.

    The bar size must match the ATR the model was trained with.
    """

    def __init__(self, bar_seconds: int = 300, period: int = 14):
        self.bar_seconds, self.period = bar_seconds, period
        self._bucket: int | None = None
        self._high = self._low = 0.0
        self._bar_close: float | None = None
        self._prev_close: float | None = None
        self._ranges: list[float] = []
        self.value: float | None = None

    def seed(self, bars: list[tuple[float, float, float]]) -> None:
        """Preload completed (high, low, close) bars so ATR is ready without a live warm-up."""
        self._bucket = None
        self._bar_close = None
        self._prev_close = None
        self._ranges.clear()
        self.value = None
        for high, low, close in bars:
            true_range = high - low
            if self._prev_close is not None:
                true_range = max(true_range, abs(high - self._prev_close), abs(low - self._prev_close))
            self._ranges = (self._ranges + [true_range])[-self.period:]
            self._prev_close = close
        if len(self._ranges) >= self.period:
            self.value = float(np.mean(self._ranges))

    def update(self, timestamp: datetime, price: float) -> None:
        bucket = int(timestamp.timestamp()) // self.bar_seconds
        if self._bucket is None:
            self._bucket, self._high, self._low = bucket, price, price
            self._bar_close = price
        elif bucket != self._bucket:
            true_range = self._high - self._low
            if self._prev_close is not None:
                true_range = max(true_range, abs(self._high - self._prev_close), abs(self._low - self._prev_close))
            self._ranges = (self._ranges + [true_range])[-self.period:]
            if len(self._ranges) >= self.period:
                self.value = float(np.mean(self._ranges))
            self._prev_close = self._bar_close
            self._bucket, self._high, self._low = bucket, price, price
            self._bar_close = price
        else:
            self._high, self._low = max(self._high, price), min(self._low, price)
            self._bar_close = price


@dataclass(frozen=True)
class RunnerLimits:
    market_start: str = "09:00"
    market_close: str = "23:30"
    flatten_minutes_before_close: int = 5
    max_trades_per_day: int = 20
    daily_loss_limit_r: float = 5.0
    daily_loss_limit_inr: float = 5000.0


def _parse_clock(value: str) -> dt_time:
    hour, minute = (int(part) for part in value.split(":"))
    return dt_time(hour, minute)


class PaperRunner:
    """Consumes ticks, queries the policy and paper-trades independently."""

    def __init__(
        self,
        policy: Callable[[np.ndarray], np.ndarray],
        writer: ShadowLogWriter,
        *,
        engine_config: EngineConfig | None = None,
        limits: RunnerLimits | None = None,
        atr_source: BarAtr | None = None,
        fixed_atr: float | None = None,
        tick_recorder: FuturesTickRecorder | None = None,
        sampling_seconds: float = POLICY_SAMPLE_SECONDS,
        observation_version: str = "legacy",
        scaler: RollingFeatureScaler | None = None,
        v2_config: dict[str, Any] | None = None,
    ):
        if fixed_atr is None and atr_source is None:
            raise ValueError("provide a BarAtr source or a fixed ATR")
        if not np.isfinite(sampling_seconds) or sampling_seconds < 0:
            raise ValueError("sampling_seconds must be finite and non-negative")
        if observation_version not in {"legacy", "v2"}:
            raise ValueError("observation_version must be 'legacy' or 'v2'")
        if observation_version == "v2" and scaler is None:
            raise ValueError("v2 paper mode requires the saved rolling scaler")
        self.policy, self.writer = policy, writer
        self.limits = limits or RunnerLimits()
        self.engine = TradeEngine(engine_config)
        self.features = TickFeatureBuilder()
        self.atr_source, self.fixed_atr = atr_source, fixed_atr
        self.tick_recorder = tick_recorder
        self.sampling_seconds = sampling_seconds
        self.observation_version = observation_version
        self.v2_config = v2_config or (load_futures_v2_config() if observation_version == "v2" else None)
        self.scaler = scaler
        self._scaler_seed = scaler.state_dict() if scaler is not None else None
        sample_config = (self.v2_config or {}).get("sampling", {})
        self._move_trigger = (
            MoveSampleTrigger(
                float(sample_config.get("min_interval_seconds", 10)),
                float(sample_config.get("max_interval_seconds", 30)),
                float(sample_config.get("move_threshold_atr", 0.25)),
            )
            if observation_version == "v2"
            else None
        )
        self._max_feed_gap_seconds = float(sample_config.get("max_feed_gap_seconds", 30))
        self._jump_atr_multiplier = float(sample_config.get("jump_atr_multiplier", 3.5))
        self._jump_rearm_samples = int(sample_config.get("jump_rearm_samples", 2))
        self._warmup_samples = int(sample_config.get("warmup_samples", 100))
        self._samples_since_reset = 0
        self._jump_guard_active = False
        self._jump_stable_ticks = 0
        self._feed_stale_reset = False
        self._last_tick_timestamp: datetime | None = None
        self._last_tick_monotonic: float | None = None
        self._last_oi: float | None = None
        self._last_volume_counter: float | None = None
        self._sample_open: float | None = None
        self._sample_high: float | None = None
        self._sample_low: float | None = None
        self._sample_volume = 0.0
        self._sample_oi: float | None = None
        self._sample_oi_change = 0.0
        self._market_features_missing = False
        self._recording_failed = False
        self._day: str | None = None
        self._day_trades = 0
        self._day_r = 0.0
        self._day_net_pnl_inr = 0.0
        self._last_price: float | None = None
        self._status_price: float | None = None
        self._status_price_at: float | None = None
        self._last_policy_intent: int | None = None
        self._entry_timestamp = ""
        self._last_policy_sample_at: datetime | None = None
        self._ema_90: float | None = None
        self._ema_300: float | None = None
        self._previous_ema_90: float | None = None

    def _reset_feature_state(self, *, reset_scaler: bool) -> None:
        self.features.reset()
        self._last_policy_sample_at = None
        self._ema_90 = self._ema_300 = None
        self._previous_ema_90 = None
        self._samples_since_reset = 0
        self._sample_open = self._sample_high = self._sample_low = None
        self._sample_volume = 0.0
        self._sample_oi = None
        self._sample_oi_change = 0.0
        self._last_oi = None
        self._last_volume_counter = None
        if self._move_trigger is not None:
            self._move_trigger.reset()
        if reset_scaler and self.scaler is not None and self._scaler_seed is not None:
            self.scaler.reset(self._scaler_seed)

    def notify_feed_poll(self, now_monotonic: float | None = None) -> None:
        """Mark stale-feed gaps even while the websocket is yielding no fresh ticks."""
        if self._last_tick_monotonic is None:
            return
        now = time.monotonic() if now_monotonic is None else now_monotonic
        if (
            now - self._last_tick_monotonic > self._max_feed_gap_seconds
            and not self._feed_stale_reset
        ):
            logger.warning(
                "PPO futures feed stale for %.1fs; resetting v2 feature warm-up and blocking entries.",
                now - self._last_tick_monotonic,
            )
            if self.observation_version == "v2":
                self._reset_feature_state(reset_scaler=True)
            self._feed_stale_reset = True

    def _volume_increment(self, volume: float | None, cumulative: bool) -> float:
        if volume is None:
            return 0.0
        value = float(volume)
        if not math.isfinite(value) or value < 0:
            raise ValueError("volume must be finite and non-negative")
        if not cumulative:
            return value
        previous = self._last_volume_counter
        self._last_volume_counter = value
        if previous is None or value < previous:
            return 0.0
        return value - previous

    def _sample_context(self, price: float, atr: float) -> np.ndarray:
        open_price = price if self._sample_open is None else self._sample_open
        high = price if self._sample_high is None else self._sample_high
        low = price if self._sample_low is None else self._sample_low
        oi = 0.0 if self._sample_oi is None else self._sample_oi
        raw = market_context_vector(
            open_price=open_price,
            high=high,
            low=low,
            close=price,
            atr=atr,
            volume=self._sample_volume,
            oi=oi,
            oi_change=self._sample_oi_change,
        )
        if self.scaler is None:
            raise RuntimeError("v2 market context cannot be normalized without its scaler")
        return self.scaler.transform_then_update(raw)

    def _accumulate_sample_tick(
        self, price: float, volume_delta: float, oi: float | None, oi_change: float
    ) -> None:
        if self._sample_open is None:
            self._sample_open = self._sample_high = self._sample_low = price
        else:
            self._sample_high = max(float(self._sample_high), price)
            self._sample_low = min(float(self._sample_low), price)
        self._sample_volume += volume_delta
        if oi is not None:
            self._sample_oi = oi
        self._sample_oi_change += oi_change

    def _finish_sample_window(self) -> None:
        self._sample_open = self._sample_high = self._sample_low = None
        self._sample_volume = 0.0
        self._sample_oi_change = 0.0

    def _market_open(self, ts: datetime) -> bool:
        if ts.weekday() >= 5:
            return False
        now = ts.time().replace(tzinfo=None)
        return _parse_clock(self.limits.market_start) <= now < _parse_clock(self.limits.market_close)

    def _must_flatten(self, ts: datetime) -> bool:
        close = _parse_clock(self.limits.market_close)
        cutoff = close.hour * 60 + close.minute - self.limits.flatten_minutes_before_close
        return ts.hour * 60 + ts.minute >= cutoff

    def _emit(self, ts: datetime, events: list[dict[str, Any]]) -> None:
        for index, event in enumerate(events):
            event = {**event, "timestamp": ts.isoformat()}
            events[index] = event
            if event["type"] == "entry":
                self._day_trades += 1
                self._entry_timestamp = event["timestamp"]
            else:
                if self.observation_version == "v2":
                    fee_points = self.engine.config.cost_points
                    net_points = float(event["pnl_points"])
                    gross_points = net_points + fee_points
                    gross = gross_points * POINT_VALUE_INR
                    charges = fee_points * POINT_VALUE_INR
                    net = net_points * POINT_VALUE_INR
                    self._day_r += float(event["pnl_r"])
                else:
                    gross_points = float(event["pnl_points"])
                    gross = gross_points * POINT_VALUE_INR
                    charges = CHARGES_INR_PER_TRADE
                    net = gross - charges
                    self._day_r += (
                        float(event["pnl_points"])
                        - CHARGES_INR_PER_TRADE / POINT_VALUE_INR
                    ) / float(event["risk_points"])
                event.update(
                    entry_timestamp=self._entry_timestamp,
                    gross_pnl_points=gross_points,
                    net_pnl_points=event["pnl_points"],
                    gross_pnl_inr=gross,
                    charges_inr=charges,
                    net_pnl_inr=net,
                )
                self._day_net_pnl_inr += event["net_pnl_inr"]
            self.writer.log(event)

    def on_tick(
        self,
        timestamp: datetime,
        price: float,
        *,
        volume: float | None = None,
        oi: float | None = None,
        volume_is_cumulative: bool = False,
    ) -> list[dict[str, Any]]:
        """Process one tick; returns the entry/exit events it produced."""
        ts = timestamp.astimezone(IST) if timestamp.tzinfo else timestamp.replace(tzinfo=IST)
        price = float(price)

        if not np.isfinite(price) or price <= 0:
            logger.warning("Ignoring invalid PPO futures tick price %r at %s.", price, ts.isoformat())
            return []
        self._status_price = price
        self._status_price_at = time.monotonic()
        if self._last_tick_timestamp is not None and ts < self._last_tick_timestamp:
            logger.warning(
                "Ignoring out-of-order PPO futures tick %s before %s.",
                ts.isoformat(),
                self._last_tick_timestamp.isoformat(),
            )
            return []
        day = ts.date().isoformat()
        if day != self._day:
            self._day, self._day_trades, self._day_r = day, 0, 0.0
            self._day_net_pnl_inr = 0.0
            if self.observation_version == "v2":
                self._reset_feature_state(reset_scaler=False)
            else:
                self.features.reset()
                self._last_policy_sample_at = None
                self._ema_90 = self._ema_300 = None
                self._previous_ema_90 = None
        if not self._market_open(ts):
            protective_events = self.engine.check_price(price)
            if protective_events:
                self._emit(ts, protective_events)
                return protective_events
            if self._must_flatten(ts):
                events = self.engine.force_close(price, "session_end")
                self._emit(ts, events)
                return events
            return []

        if self.observation_version == "v2":
            missing_market_fields = [
                name for name, value in (("volume", volume), ("OI", oi)) if value is None
            ]
            if missing_market_fields and not self._market_features_missing:
                logger.warning(
                    "V2 PPO market feed is missing %s; zero-valued features will be used until restored.",
                    ", ".join(missing_market_fields),
                )
                self._market_features_missing = True
            elif not missing_market_fields and self._market_features_missing:
                logger.info("V2 PPO market feed volume/OI features recovered.")
                self._market_features_missing = False

        previous_price = self._last_price
        elapsed_since_tick = (
            (ts - self._last_tick_timestamp).total_seconds()
            if self._last_tick_timestamp is not None
            else 0.0
        )
        data_gap = self.observation_version == "v2" and (
            self._feed_stale_reset or elapsed_since_tick > self._max_feed_gap_seconds
        )
        if data_gap:
            if not self._feed_stale_reset:
                logger.warning(
                    "PPO futures timestamp gap %.1fs; resetting v2 feature warm-up and blocking entries.",
                    elapsed_since_tick,
                )
                self._reset_feature_state(reset_scaler=True)
            previous_price = None
            self._feed_stale_reset = False

        if self.atr_source is not None:
            self.atr_source.update(ts, price)
        atr = self.fixed_atr if self.fixed_atr is not None else self.atr_source.value
        volume_delta = self._volume_increment(volume, volume_is_cumulative)
        oi_value = None if oi is None else float(oi)
        if oi_value is not None and (not math.isfinite(oi_value) or oi_value < 0):
            raise ValueError("OI must be finite and non-negative")
        oi_change = (
            oi_value - self._last_oi
            if oi_value is not None and self._last_oi is not None
            else 0.0
        )
        if oi_value is not None:
            self._last_oi = oi_value

        price_jump = bool(
            self.observation_version == "v2"
            and atr is not None
            and atr > 0
            and previous_price is not None
            and abs(price - previous_price) > self._jump_atr_multiplier * atr
        )
        jump_tick = False
        if self.observation_version == "v2":
            if self._jump_guard_active:
                if not price_jump:
                    self._jump_stable_ticks += 1
                else:
                    self._jump_stable_ticks = 0
                if self._jump_stable_ticks >= self._jump_rearm_samples:
                    self._jump_guard_active = False
                    self._jump_stable_ticks = 0
                    logger.info("PPO price-jump guard re-armed after stable ticks.")
            elif price_jump:
                jump_tick = True
                self._jump_guard_active = True
                self._jump_stable_ticks = 0
                logger.warning(
                    "PPO futures price jump %.2f exceeds %.2fx ATR %.2f; new entries paused.",
                    abs(price - float(previous_price)),
                    self._jump_atr_multiplier,
                    float(atr),
                )
                self._reset_feature_state(reset_scaler=True)

        if self.tick_recorder is not None:
            try:
                if self.observation_version == "v2":
                    if data_gap and hasattr(self.tick_recorder, "reset_v2_window"):
                        self.tick_recorder.reset_v2_window()
                    self.tick_recorder.record(
                        ts,
                        price,
                        atr,
                        volume_delta=volume_delta,
                        oi=oi_value,
                        oi_change=oi_change,
                        jump_flag=jump_tick or price_jump,
                        gap_flag=data_gap,
                        force_sample=jump_tick or price_jump,
                    )
                else:
                    self.tick_recorder.record(ts, price, atr)
            except (OSError, ValueError):
                if not self._recording_failed:
                    logger.exception("PPO futures tick recording failed; retrying on the next tick")
                self._recording_failed = True
            else:
                if self._recording_failed:
                    logger.info("PPO futures tick recording recovered")
                self._recording_failed = False

        if self.observation_version == "v2" and not price_jump:
            self._accumulate_sample_tick(price, volume_delta, oi_value, oi_change)

        self._last_price = price
        self._last_tick_timestamp = ts
        self._last_tick_monotonic = time.monotonic()

        # Protective levels run on every received valid tick, not only inference samples.
        protective_events = self.engine.check_price(price)
        if protective_events:
            self._emit(ts, protective_events)
            return protective_events

        if self._must_flatten(ts):
            events = self.engine.force_close(price, "session_end")
            self._emit(ts, events)
            return events

        if atr is None or atr <= 0:
            return []

        if self.observation_version == "v2":
            is_policy_sample = self._move_trigger.due(ts, price, atr)
        else:
            is_policy_sample = (
                self._last_policy_sample_at is None
                or (ts - self._last_policy_sample_at).total_seconds() >= self.sampling_seconds
            )
        if is_policy_sample:
            if self.observation_version == "v2" and (
                jump_tick or self._jump_guard_active
            ):
                return []
            self._last_policy_sample_at = ts
            if self.observation_version == "v2":
                market_context = self._sample_context(price, atr)
                self.features.update(price, market_context)
                self._move_trigger.commit(ts, price)
                self._samples_since_reset += 1
                self._finish_sample_window()
                self._update_ema_trend(price)
                if self._samples_since_reset < self._warmup_samples:
                    return []
            else:
                self.features.update(price)
                self._update_ema_trend(price)

        if not is_policy_sample:
            return []
        observation = self.features.observation(
            atr,
            self.engine,
            include_trail_active=self.observation_version == "v2",
        )
        if self.engine.config.confirmed_reversal_exit:
            observation = np.append(
                observation,
                np.float32(self.engine.reversal_streak / self.engine.config.reversal_confirmation_count),
            )
        action = np.clip(np.asarray(self.policy(observation), dtype=np.float32).reshape(-1), 0.0, 1.0)
        intent = map_action(action)[0]
        self._last_policy_intent = intent
        if (
            self.engine.side == FLAT
            and intent != FLAT
            and not self._ema_trend_allows_entry(intent, price, atr)
        ):
            action = action.copy()
            action[0] = 0.5
        halt_reasons = []
        if self._day_trades >= self.limits.max_trades_per_day:
            halt_reasons.append("max_trades_per_day")
        if self._day_r <= -self.limits.daily_loss_limit_r:
            halt_reasons.append("daily_loss_limit")
        if self._day_net_pnl_inr <= -self.limits.daily_loss_limit_inr:
            halt_reasons.append("daily_loss_limit_inr")
        halted = bool(halt_reasons)
        momentum = self.features.momentum_atr(atr)
        intent = map_action(action)[0]
        gate = (
            "not_applicable" if intent == FLAT
            else "pass" if self.engine._momentum_supports(intent, momentum)
            else "blocked"
        )
        if self.engine.side != FLAT:
            entry_block = "position_open"
        elif halted:
            entry_block = ",".join(halt_reasons)
        elif intent == FLAT:
            entry_block = "policy_hold"
        elif gate == "blocked":
            entry_block = "momentum_mismatch"
        else:
            entry_block = "none"
        allow_entry = not halted
        events = self.engine.step(
            price, atr, action, allow_entry=allow_entry,
            momentum=momentum,
        )
        self._emit(ts, events)
        return events

    def log_heartbeat(self) -> None:
        price = "unavailable"
        if self._status_price is not None and self._status_price_at is not None:
            price = f"{self._status_price:.2f} age={time.monotonic() - self._status_price_at:.0f}s"
        if self.fixed_atr is not None:
            atr = "fixed"
        else:
            assert self.atr_source is not None
            readiness = "ready" if self.atr_source.value is not None and self.atr_source.value > 0 else "waiting"
            atr = f"{readiness}:{len(self.atr_source._ranges)}/{self.atr_source.period}"
        side_names = {-1: "SHORT", 0: "FLAT", 1: "LONG"}
        position = side_names[self.engine.side]
        unrealized = "n/a"
        if self.engine.side != FLAT and self._status_price is not None:
            gross = self.engine.side * (self._status_price - self.engine.entry) * POINT_VALUE_INR
            unrealized = f"{gross:+.2f}"
        intent = "none" if self._last_policy_intent is None else side_names[self._last_policy_intent]
        v2_state = ""
        if self.observation_version == "v2":
            feed = "STALE" if self._feed_stale_reset else "OK"
            v2_state = (
                f" feed={feed} jump_guard={self._jump_guard_active} "
                f"warmup={self._samples_since_reset}/{self._warmup_samples}"
            )
        heartbeat_logger.info(
            "PPO heartbeat price=%s ATR=%s position=%s unrealized_gross_INR=%s day_net_INR=%.2f intent=%s%s",
            price, atr, position, unrealized, self._day_net_pnl_inr, intent, v2_state,
        )

    def _update_ema_trend(self, price: float) -> None:
        if self._ema_90 is None or self._ema_300 is None:
            self._ema_90 = self._ema_300 = price
            self._previous_ema_90 = price
        else:
            self._previous_ema_90 = self._ema_90
            self._ema_90 += (price - self._ema_90) * 2.0 / (EMA_FAST_PERIOD + 1)
            self._ema_300 += (price - self._ema_300) * 2.0 / (EMA_SLOW_PERIOD + 1)

    def _ema_trend_allows_entry(self, intent: int, price: float, atr: float) -> bool:
        if self._ema_90 is None or self._ema_300 is None or self._previous_ema_90 is None:
            return False
        if intent > 0:
            return (
                price > self._ema_90 > self._ema_300
                and self._ema_90 - self._ema_300 >= EMA_MIN_SEP_ATR * atr
                and self._ema_90 > self._previous_ema_90
            )
        return (
            price < self._ema_90 < self._ema_300
            and self._ema_300 - self._ema_90 >= EMA_MIN_SEP_ATR * atr
            and self._ema_90 < self._previous_ema_90
        )

    def close_open_position(self, reason: str = "runner_stopped") -> list[dict[str, Any]]:
        if self._last_price is None:
            return []
        events = self.engine.force_close(self._last_price, reason)
        self._emit(datetime.now(IST), events)
        return events


def default_model_path() -> Path:
    configured_path = os.getenv(MODEL_PATH_ENV, "").strip()
    if configured_path:
        return Path(configured_path).expanduser()
    return (
        Path(__file__).resolve().parent / "models" / "ppo_futures_v2"
        / "futures_exit3_ema_notrail_seed123_v1.zip"
    )


def infer_observation_version(model_path: Path, requested: str = "auto") -> str:
    if requested not in {"auto", "legacy", "v2"}:
        raise ValueError("model version must be auto, legacy or v2")
    if requested != "auto":
        return requested
    metadata_path = model_path.with_name(model_path.stem + "_metadata.json")
    if metadata_path.is_file():
        with metadata_path.open(encoding="utf-8") as handle:
            metadata = json.load(handle)
        if metadata.get("schema_version") == 2 and metadata.get("observation_version") == "v2":
            return "v2"
        return "legacy"
    if model_path.parent.name.lower() == "ppo_futures_v2":
        return "v2"
    return "legacy"


def load_v2_model_config(model_path: Path) -> dict[str, Any]:
    metadata_path = model_path.with_name(model_path.stem + "_metadata.json")
    if not metadata_path.is_file():
        return load_futures_v2_config()
    with metadata_path.open(encoding="utf-8") as handle:
        metadata = json.load(handle)
    config_name = metadata.get("config_file")
    if config_name is None:
        config = load_futures_v2_config()
    else:
        if not isinstance(config_name, str) or Path(config_name).name != config_name:
            raise ValueError("v2 model metadata contains an invalid config_file")
        config_path = model_path.with_name(config_name)
        if not config_path.is_file():
            raise FileNotFoundError(f"v2 model config not found at {config_path}")
        config = load_futures_v2_config(config_path)
    count = engine_config_from_futures_v2_config(config).reversal_confirmation_count
    metadata_count = metadata.get("reversal_confirmation_count")
    if metadata_count is not None and (type(metadata_count) is not int or metadata_count != count):
        raise ValueError("v2 model metadata reversal confirmation count does not match config")
    if config_name is None and metadata_count is None and count != 2:
        raise ValueError("v2 model without a saved config or confirmation metadata requires count 2")
    return config


def load_v2_scaler(model_path: Path, config: dict[str, Any] | None = None) -> RollingFeatureScaler:
    saved_config = config or load_v2_model_config(model_path)
    scaler = RollingFeatureScaler(**saved_config["scaler"])
    scaler_path = model_path.with_name(model_path.stem + "_scaler.json")
    metadata_path = model_path.with_name(model_path.stem + "_metadata.json")
    if not metadata_path.is_file():
        raise FileNotFoundError(f"v2 PPO metadata not found at {metadata_path}")
    if not scaler_path.is_file():
        raise FileNotFoundError(f"v2 PPO scaler state not found at {scaler_path}")
    try:
        with metadata_path.open(encoding="utf-8") as handle:
            metadata = json.load(handle)
        expected_features = list(FEATURE_NAMES_V2) + ["pending_reversal_fraction"]
        if (
            metadata.get("schema_version") != 2
            or metadata.get("observation_version") != "v2"
            or metadata.get("observation_features") != expected_features
            or metadata.get("scaler_file") != scaler_path.name
        ):
            raise ValueError("metadata feature contract or scaler file does not match v2 runner")
        with scaler_path.open(encoding="utf-8") as handle:
            scaler.load_state_dict(json.load(handle))
    except (OSError, json.JSONDecodeError, TypeError, ValueError) as exc:
        raise ValueError(f"Could not load compatible v2 scaler state at {scaler_path}: {exc}") from exc
    return scaler


def load_policy(
    model_path: Path, observation_version: str = "auto"
) -> Callable[[np.ndarray], np.ndarray]:
    version = infer_observation_version(model_path, observation_version)
    if not model_path.exists():
        raise FileNotFoundError(
            f"PPO model not found at {model_path}. Commit it to git (models/ is deployed from the repo) "
            "or point the runner at an existing model."
        )
    if version == "v2":
        load_v2_model_config(model_path)
        metadata_path = model_path.with_name(model_path.stem + "_metadata.json")
        if not metadata_path.is_file():
            raise FileNotFoundError(f"v2 PPO metadata not found at {metadata_path}")
        with metadata_path.open(encoding="utf-8") as handle:
            metadata = json.load(handle)
        if (
            metadata.get("schema_version") != 2
            or metadata.get("observation_version") != "v2"
            or metadata.get("observation_features")
            != list(FEATURE_NAMES_V2) + ["pending_reversal_fraction"]
        ):
            raise ValueError("v2 model metadata does not match the current observation contract")
    from numpy_ppo import load_numpy_policy

    model = load_numpy_policy(model_path)
    if model is None:
        from stable_baselines3 import PPO

        model = PPO.load(str(model_path))
    shape = tuple(model.observation_space.shape)
    legacy_shapes = {(OBSERVATION_SIZE,), (OBSERVATION_SIZE + 1,)}
    v2_shapes = {(OBSERVATION_SIZE_V2,), (OBSERVATION_SIZE_V2 + 1,)}
    supported_shapes = v2_shapes if version == "v2" else legacy_shapes
    if shape not in supported_shapes:
        raise SystemExit(
            f"Model expects observations of shape {shape} but the trading policy produces "
            f"{sorted(supported_shapes)} for {version} mode."
        )

    def predict(observation: np.ndarray) -> np.ndarray:
        model_observation = np.asarray(observation, dtype=np.float32).reshape(-1)
        if version == "v2":
            full_size = OBSERVATION_SIZE_V2 + 1
            if shape == (OBSERVATION_SIZE_V2,) and model_observation.size == full_size:
                model_observation = model_observation[:OBSERVATION_SIZE_V2]
        elif shape == (OBSERVATION_SIZE,) and model_observation.size == OBSERVATION_SIZE + 1:
            model_observation = model_observation[:OBSERVATION_SIZE]
        if model_observation.shape != shape:
            raise ValueError(
                f"Policy observation has shape {model_observation.shape}; model expects {shape}."
            )
        return model.predict(model_observation, deterministic=True)[0]

    return predict


def csv_ticks(path: Path) -> Iterator[MarketTick]:
    """Replay timestamp/price rows with optional per-tick volume and OI."""
    with path.open(newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            lowered = {str(key).strip().lower(): value for key, value in row.items()}
            price = lowered.get("close") or lowered.get("price")
            yield MarketTick(
                datetime.fromisoformat(lowered["timestamp"]),
                float(price),
                None if not lowered.get("volume") else float(lowered["volume"]),
                None if not lowered.get("oi") else float(lowered["oi"]),
                False,
            )


def angel_ticks(
    token: str, exchange: str, poll_seconds: float, on_poll: Callable[[], None] | None = None
) -> Iterator[MarketTick]:
    """Live LTP via the Angel One websocket, independent of the rule engine."""
    from angel_one.smart_stream import get_shared_tick_store

    # Shared with the main bot: reuses its websocket and cached login session.
    store = get_shared_tick_store()
    if store is None:
        raise RuntimeError("Angel One websocket unavailable; paper runner needs live ticks.")
    last_seen = None
    while True:
        if on_poll is not None:
            on_poll()
        store.ensure_subscribed(token, exchange)
        record = store.get(token, max_age=15.0)
        if record is not None and record["received_at"] != last_seen:
            last_seen = record["received_at"]
            yield MarketTick(
                datetime.now(IST),
                float(record["ltp"]),
                None if record.get("trade_volume") is None else float(record["trade_volume"]),
                None if record.get("open_interest") is None else float(record["open_interest"]),
                True,
            )
        time.sleep(poll_seconds)


def resolve_front_month_token() -> str:
    """MCX_CRUDE_FUTURE_TOKEN override, else the nearest-expiry CRUDEOIL future."""
    import os
    from config import MCX_CRUDE_FUTURE
    from angel_one.instrument_reader import InstrumentReader

    override = os.getenv("MCX_CRUDE_FUTURE_TOKEN", "").strip()
    if override:
        return override
    contract = InstrumentReader(crude_only=True).find_nearest_future(
        MCX_CRUDE_FUTURE.symbol,
        instrument_type=MCX_CRUDE_FUTURE.future_instrument_type,
        exchange=MCX_CRUDE_FUTURE.exchange,
    )
    if not contract or not contract.get("token"):
        raise RuntimeError("could not resolve the MCX crude futures token")
    return str(contract["token"])


def historical_atr_bars(
    client: Any, token: str, exchange: str, bar_seconds: int, count: int, now: datetime | None = None
) -> list[tuple[float, float, float]]:
    """Completed (high, low, close) bars aggregated from 1-minute broker candles."""
    now = now or datetime.now(IST)
    now = now.replace(tzinfo=IST) if now.tzinfo is None else now.astimezone(IST)
    lookback = timedelta(seconds=bar_seconds * (count + 2) + 3600)
    response = client.get_candle_data(
        token,
        "ONE_MINUTE",
        (now - lookback).strftime("%Y-%m-%d %H:%M"),
        now.strftime("%Y-%m-%d %H:%M"),
        exchange=exchange,
    )
    rows = response.get("data") if isinstance(response, dict) else None
    current_bucket = int(now.timestamp()) // bar_seconds
    buckets: dict[int, tuple[datetime, float, float, float]] = {}
    for row in rows or []:
        try:
            ts = datetime.fromisoformat(str(row[0]))
            ts = ts.replace(tzinfo=IST) if ts.tzinfo is None else ts
            bucket = int(ts.timestamp()) // bar_seconds
            if bucket >= current_bucket:
                continue
            high, low, close = float(row[2]), float(row[3]), float(row[4])
        except (TypeError, ValueError, IndexError):
            continue
        entry = buckets.get(bucket)
        if entry is None:
            buckets[bucket] = (ts, high, low, close)
        else:
            last_ts, old_high, old_low, old_close = entry
            buckets[bucket] = (
                max(ts, last_ts),
                max(old_high, high),
                min(old_low, low),
                close if ts >= last_ts else old_close,
            )
    ordered = [
        (buckets[key][1], buckets[key][2], buckets[key][3])
        for key in sorted(buckets)
    ]
    return ordered[-count:]


def seed_atr_from_history(atr: BarAtr, token: str, exchange: str) -> bool:
    """Best-effort ATR preload using the shared login session (a new login would drop the feed)."""
    try:
        from angel_one.smart_stream import get_shared_tick_store

        store = get_shared_tick_store()
        client = getattr(store, "_client", None)
        if client is None:
            logger.warning("PPO ATR history unavailable; live bar warm-up will continue.")
            return False
        for attempt in range(3):
            try:
                bars = historical_atr_bars(client, token, exchange, atr.bar_seconds, atr.period + 1)
                break
            except Exception as exc:
                if "exceeding access rate" not in str(exc).lower() or attempt == 2:
                    raise
                delay = 3 * (2 ** attempt)
                logger.warning(
                    "PPO ATR history rate-limited; retrying in %ds (attempt %d/3).",
                    delay, attempt + 1,
                )
                time.sleep(delay)
        atr.seed(bars)
        if atr.value is None:
            logger.warning(
                "PPO ATR history returned %d completed bars; %d required. Retrying while live warm-up continues.",
                len(bars),
                atr.period,
            )
            return False
        logger.info("PPO ATR seeded from %d historical bars; ATR=%s", len(bars), atr.value)
        return True
    except Exception:
        logger.exception("Could not seed PPO ATR from history; falling back to live warm-up.")
        return False


def run_live_forever(
    model_path: Path | None = None,
    retry_seconds: float = 60.0,
    stop_event: threading.Event | None = None,
) -> None:
    """Live PPO paper loop for a background thread: never raises, restarts on failure."""
    model_path = model_path or default_model_path()
    stop_event = stop_event or threading.Event()
    sink = PpoSheetSink()
    while not stop_event.is_set():
        runner = None
        recorder = None
        try:
            version = infer_observation_version(model_path)
            saved_config = load_v2_model_config(model_path) if version == "v2" else None
            scaler = load_v2_scaler(model_path, saved_config) if saved_config is not None else None
            token = resolve_front_month_token()
            atr = BarAtr(300)
            if stop_event.wait(2.0):
                break
            seed_atr_from_history(atr, token, "MCX")
            if os.getenv("ENABLE_PPO_FUTURES_RECORDING", "1").strip().lower() not in {
                "0", "false", "no"
            }:
                if version == "v2":
                    sampling = saved_config["sampling"]
                    recorder = FuturesTickRecorder(
                        token,
                        schema_version=2,
                        min_interval_seconds=sampling["min_interval_seconds"],
                        max_interval_seconds=sampling["max_interval_seconds"],
                        move_threshold_atr=sampling["move_threshold_atr"],
                    )
                else:
                    recorder = FuturesTickRecorder(token)
            runner = PaperRunner(
                load_policy(model_path),
                ShadowLogWriter(LOG_DIR, sheet_sink=sink),
                engine_config=(
                    engine_config_from_futures_v2_config(saved_config)
                    if version == "v2"
                    else EngineConfig(
                        0.0, 0.0, trailing_enabled=False, confirmed_reversal_exit=True
                    )
                ),
                sampling_seconds=POLICY_SAMPLE_SECONDS,
                atr_source=atr,
                tick_recorder=recorder,
                observation_version=version,
                scaler=scaler,
                v2_config=saved_config,
            )
            if runner.tick_recorder is not None:
                worksheet = "PPO_Futures_Samples_v2" if version == "v2" else "PPO_Futures_Samples"
                logger.info("PPO futures recording enabled: Google Sheet %s", worksheet)
            else:
                logger.info("PPO futures tick recording disabled via ENABLE_PPO_FUTURES_RECORDING")
            last_atr_seed_attempt = time.monotonic()
            last_heartbeat = time.monotonic()

            def heartbeat_on_poll() -> None:
                nonlocal last_heartbeat
                runner.notify_feed_poll()
                now = time.monotonic()
                if now - last_heartbeat >= 60.0:
                    runner.log_heartbeat()
                    last_heartbeat = now

            for tick in angel_ticks(token, "MCX", 0.25, heartbeat_on_poll):
                if stop_event.is_set():
                    break
                if atr.value is None and time.monotonic() - last_atr_seed_attempt >= retry_seconds:
                    seed_atr_from_history(atr, token, "MCX")
                    last_atr_seed_attempt = time.monotonic()
                if isinstance(tick, MarketTick):
                    runner.on_tick(
                        tick.timestamp,
                        tick.price,
                        volume=tick.volume,
                        oi=tick.oi,
                        volume_is_cumulative=tick.volume_is_cumulative,
                    )
                else:
                    timestamp, price = tick
                    runner.on_tick(timestamp, price)
        except BaseException:  # SystemExit from load_policy must not kill the host process
            logger.exception("PPO paper runner failed; retrying in %.0fs", retry_seconds)
        finally:
            if runner is not None:
                runner.close_open_position()
            if recorder is not None:
                recorder.close()
        stop_event.wait(retry_seconds)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", type=Path, default=default_model_path())
    parser.add_argument("--mode", choices=("auto", "legacy", "v2"), default="auto")
    parser.add_argument("--source", choices=("csv", "angel"), required=True)
    parser.add_argument("--ticks", type=Path, help="CSV with timestamp,price (csv source)")
    parser.add_argument("--token", help="MCX instrument token (angel source)")
    parser.add_argument("--exchange", default="MCX")
    parser.add_argument("--poll-seconds", type=float, default=0.25)
    parser.add_argument("--atr", type=float, help="fixed ATR in price points (default: bar ATR)")
    parser.add_argument("--atr-bar-seconds", type=int, default=300)
    # The Rs 50 per-trade friction (brokerage + slippage) is charged once in paper-trade records.
    parser.add_argument("--slippage-points", type=float)
    parser.add_argument("--no-sheet", action="store_true", help="skip PPO Google Sheet logging")
    parser.add_argument("--cost-points", type=float)
    parser.add_argument("--no-futures-recording", action="store_true")
    parser.add_argument("--local-logs", action="store_true", help="write event and summary files locally")
    parser.add_argument("--log-dir", type=Path, default=LOG_DIR, help="directory used with --local-logs")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    if args.source == "csv" and not args.ticks:
        parser.error("--ticks is required for --source csv")
    if args.source == "angel" and not args.token:
        parser.error("--token is required for --source angel")

    if args.source == "angel":
        # Long-running live mode: restart after any failure instead of exiting.
        while True:
            try:
                run_once(args, args.model)
                return
            except KeyboardInterrupt:
                return
            except BaseException:
                logger.exception("Paper runner crashed; retrying in 60s.")
                time.sleep(60)
    run_once(args, args.model)


def run_once(args, model_path: Path) -> None:
    version = infer_observation_version(model_path, getattr(args, "mode", "auto"))
    saved_config = load_v2_model_config(model_path) if version == "v2" else None
    scaler = load_v2_scaler(model_path, saved_config) if saved_config is not None else None
    if version == "v2":
        engine_config = engine_config_from_futures_v2_config(saved_config)
        if getattr(args, "slippage_points", None) is not None:
            engine_config = replace(engine_config, slippage_points=args.slippage_points)
        if getattr(args, "cost_points", None) is not None:
            engine_config = replace(engine_config, cost_points=args.cost_points)
    else:
        engine_config = EngineConfig(
            getattr(args, "slippage_points", None) or 0.0,
            getattr(args, "cost_points", None) or 0.0,
            trailing_enabled=False,
            confirmed_reversal_exit=True,
        )
    policy = (
        load_policy(model_path)
        if getattr(args, "mode", "auto") == "auto"
        else load_policy(model_path, version)
    )
    sink = None if args.no_sheet else PpoSheetSink()
    token = getattr(args, "token", None) or "CSV"
    recorder = None
    if version == "v2" and not getattr(args, "no_futures_recording", False):
        sampling = saved_config["sampling"]
        recorder = FuturesTickRecorder(
            token,
            schema_version=2,
            min_interval_seconds=sampling["min_interval_seconds"],
            max_interval_seconds=sampling["max_interval_seconds"],
            move_threshold_atr=sampling["move_threshold_atr"],
        )
    runner = PaperRunner(
        policy,
        ShadowLogWriter(args.log_dir, sheet_sink=sink, local_logging=args.local_logs),
        engine_config=engine_config,
        sampling_seconds=POLICY_SAMPLE_SECONDS,
        atr_source=None if args.atr else BarAtr(args.atr_bar_seconds),
        fixed_atr=args.atr,
        observation_version=version,
        scaler=scaler,
        v2_config=saved_config,
        tick_recorder=recorder,
    )
    ticks = csv_ticks(args.ticks) if args.source == "csv" else angel_ticks(args.token, args.exchange, args.poll_seconds)
    try:
        for tick in ticks:
            if isinstance(tick, MarketTick):
                events = runner.on_tick(
                    tick.timestamp,
                    tick.price,
                    volume=tick.volume,
                    oi=tick.oi,
                    volume_is_cumulative=tick.volume_is_cumulative,
                )
            else:
                timestamp, price = tick
                events = runner.on_tick(timestamp, price)
            for event in events:
                logger.info("%s %s", event["type"].upper(), {k: round(v, 3) if isinstance(v, float) else v for k, v in event.items()})
    except KeyboardInterrupt:
        pass
    finally:
        runner.close_open_position()
        if recorder is not None:
            recorder.close()
        if sink is not None:
            sink.close()


if __name__ == "__main__":
    main()
