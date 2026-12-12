"""Shared tick-level trading logic for the independent crude PPO agent.

The same ``TickFeatureBuilder`` and ``TradeEngine`` drive both training
(``CrudeTradingEnv``) and paper trading (``crude_ppo_paper_runner``), so the
agent sees identical observations and fills in both places.
"""

from __future__ import annotations

import json
import math
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

MIN_REWARD_RISK_RATIO = 1.0
TRAILING_GAP_R_BOUNDS = (0.5, 1.0)

FLAT, LONG, SHORT = 0, 1, -1
SIDE_NAMES = {FLAT: "FLAT", LONG: "LONG", SHORT: "SHORT"}
SL_ATR_BOUNDS = (0.8, 1.8)
MIN_ENTRY_TARGET_RR = 1.0  # every new trade must aim for at least this RR
TP_RR_BOUNDS = (MIN_ENTRY_TARGET_RR, 2.0)
# Minimum signed momentum (ATR units) for 5- and 20-tick entry confirmation.
MIN_ENTRY_MOMENTUM_ATR = (0.05, 0.1)
# Mirrors trading_crude.py: the trail arms after a fixed premium gain and the
# stop jumps to entry + buffer the moment it does.
TRAIL_ACTIVATION_POINTS = 12.0
TRAIL_BREAKEVEN_BUFFER_POINTS = 1.0
MOMENTUM_WINDOWS = (5, 20, 100)
VOLATILITY_WINDOWS = (20, 100)
_EMA_FAST, _EMA_SLOW = 20, 100
FUTURES_V2_CONFIG_PATH = Path(__file__).with_name("ppo_futures_v2.json")

FEATURE_NAMES = (
    *(f"momentum_{w}_atr" for w in MOMENTUM_WINDOWS),
    *(f"volatility_{w}_atr" for w in VOLATILITY_WINDOWS),
    "distance_to_window_high_atr",
    "distance_to_window_low_atr",
    "distance_to_ema_fast_atr",
    "distance_to_ema_slow_atr",
    "atr_fraction",
    "position_flat",
    "position_long",
    "position_short",
    "unrealized_r",
    "stop_gap_atr",
    "target_gap_atr",
    "max_favorable_r",
    "hold_ticks_scaled",
    "target_rr",
)
OBSERVATION_SIZE = len(FEATURE_NAMES)
MARKET_CONTEXT_FEATURE_NAMES = (
    "sample_open_offset_atr",
    "sample_high_offset_atr",
    "sample_low_offset_atr",
    "sample_range_atr",
    "log_volume",
    "log_oi",
    "signed_log_oi_change",
)
FEATURE_NAMES_V2 = (
    *FEATURE_NAMES,
    *MARKET_CONTEXT_FEATURE_NAMES,
    "trailing_gap_r",
    "trail_active",
)
OBSERVATION_SIZE_V2 = len(FEATURE_NAMES_V2)


def _lerp(value: float, bounds: tuple[float, float]) -> float:
    return bounds[0] + float(np.clip(value, 0.0, 1.0)) * (bounds[1] - bounds[0])


def map_action(
    action: Sequence[float],
    *,
    sl_atr_bounds: tuple[float, float] = SL_ATR_BOUNDS,
    tp_rr_bounds: tuple[float, float] = TP_RR_BOUNDS,
    trailing_gap_r_bounds: tuple[float, float] = TRAILING_GAP_R_BOUNDS,
) -> tuple[int, float, float, float]:
    """Map a 4-value action in [0, 1] to (intent, SL ATR mult, target RR, trail gap R).

    Intent is SHORT below 1/3, LONG above 2/3, otherwise hold/stay flat.
    """
    a = np.asarray(action, dtype=float).reshape(-1)
    if a.size != 4 or not np.all(np.isfinite(a)):
        raise ValueError("action must contain four finite values")
    intent = SHORT if a[0] < 1 / 3 else LONG if a[0] > 2 / 3 else FLAT
    return (
        intent,
        _lerp(a[1], sl_atr_bounds),
        _lerp(a[2], tp_rr_bounds),
        _lerp(a[3], trailing_gap_r_bounds),
    )


@dataclass(frozen=True)
class EngineConfig:
    slippage_points: float = 0.0  # adverse slippage applied to every fill
    cost_points: float = 0.0  # round-trip fees, deducted at exit
    min_risk_points: float = 1e-6
    # Tunable action ranges and entry gate (defaults are the module constants).
    sl_atr_bounds: tuple[float, float] = SL_ATR_BOUNDS
    tp_rr_bounds: tuple[float, float] = TP_RR_BOUNDS
    trailing_gap_r_bounds: tuple[float, float] = TRAILING_GAP_R_BOUNDS
    min_entry_momentum_atr: tuple[float, ...] = MIN_ENTRY_MOMENTUM_ATR
    trail_activation_points: float = TRAIL_ACTIVATION_POINTS
    trail_activation_r: float | None = None
    trail_breakeven_buffer_points: float = TRAIL_BREAKEVEN_BUFFER_POINTS
    trailing_enabled: bool = True
    confirmed_reversal_exit: bool = False
    reversal_confirmation_count: int = 2

    def __post_init__(self) -> None:
        if type(self.reversal_confirmation_count) is not int or self.reversal_confirmation_count < 1:
            raise ValueError("reversal_confirmation_count must be a positive integer")
        for name in (
            "slippage_points",
            "cost_points",
            "min_risk_points",
            "trail_activation_points",
            "trail_breakeven_buffer_points",
        ):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and non-negative")
        for name in ("sl_atr_bounds", "tp_rr_bounds", "trailing_gap_r_bounds"):
            bounds = getattr(self, name)
            if (
                len(bounds) != 2
                or not all(math.isfinite(b) for b in bounds)
                or bounds[0] <= 0
                or bounds[1] < bounds[0]
            ):
                raise ValueError(f"{name} must be two positive, ordered, finite values")
        if len(self.min_entry_momentum_atr) > len(MOMENTUM_WINDOWS) or not all(
            math.isfinite(m) for m in self.min_entry_momentum_atr
        ):
            raise ValueError("min_entry_momentum_atr needs finite values, one per leading window")
        if self.trail_activation_r is not None and (
            not math.isfinite(self.trail_activation_r) or self.trail_activation_r < 0
        ):
            raise ValueError("trail_activation_r must be finite and non-negative")


def load_futures_v2_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load and validate the versioned futures PPO settings."""
    config_path = Path(path) if path is not None else FUTURES_V2_CONFIG_PATH
    try:
        with config_path.open(encoding="utf-8") as handle:
            config = json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Could not load futures PPO v2 config at {config_path}: {exc}") from exc
    if not isinstance(config, dict) or config.get("schema_version") != 2:
        raise ValueError("futures PPO config must have schema_version 2")
    if not isinstance(config.get("model_directory"), str) or not config["model_directory"].strip():
        raise ValueError("futures PPO v2 config needs a model_directory")
    for section_name, keys in (
        ("sampling", ("min_interval_seconds", "max_interval_seconds", "move_threshold_atr",
                      "max_feed_gap_seconds", "jump_atr_multiplier", "jump_rearm_samples",
                      "warmup_samples")),
        ("scaler", ("window_size", "min_samples", "epsilon")),
    ):
        section = config.get(section_name)
        if not isinstance(section, dict) or any(key not in section for key in keys):
            raise ValueError(f"futures PPO v2 config needs {section_name} settings")
        for key in keys:
            value = section[key]
            if not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{section_name}.{key} must be finite and positive")
    if config["sampling"]["max_interval_seconds"] < config["sampling"]["min_interval_seconds"]:
        raise ValueError("sampling max interval must be at least its minimum interval")
    if config["sampling"]["max_feed_gap_seconds"] < config["sampling"]["max_interval_seconds"]:
        raise ValueError("sampling max feed gap must not be shorter than its maximum sample interval")
    if config["sampling"]["jump_rearm_samples"] < 1:
        raise ValueError("sampling.jump_rearm_samples must be at least one")
    if config["scaler"]["min_samples"] > config["scaler"]["window_size"]:
        raise ValueError("scaler.min_samples cannot exceed scaler.window_size")
    training = config.get("training")
    if not isinstance(training, dict):
        raise ValueError("futures PPO v2 config needs training settings")
    lookback_days = training.get("lookback_days")
    holdout_fraction = training.get("holdout_fraction")
    if not isinstance(lookback_days, int) or lookback_days < 1:
        raise ValueError("training.lookback_days must be a positive integer")
    if (
        not isinstance(holdout_fraction, (int, float))
        or not math.isfinite(holdout_fraction)
        or not 0 < holdout_fraction < 1
    ):
        raise ValueError("training.holdout_fraction must be between zero and one")

    engine_values = config.get("engine")
    if not isinstance(engine_values, dict):
        raise ValueError("futures PPO v2 config needs an engine object")
    try:
        engine_values = dict(engine_values)
        for name in ("sl_atr_bounds", "tp_rr_bounds", "trailing_gap_r_bounds", "min_entry_momentum_atr"):
            if name in engine_values:
                engine_values[name] = tuple(engine_values[name])
        engine_config = EngineConfig(**engine_values)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid futures PPO v2 engine config: {exc}") from exc
    if engine_config.tp_rr_bounds[0] < 1.1 or engine_config.tp_rr_bounds[1] > 1.3:
        raise ValueError("futures PPO v2 target RR bounds must remain within 1.1-1.3")
    if engine_config.trailing_enabled and engine_config.trail_activation_r is None and engine_config.trail_activation_points <= 0:
        raise ValueError("futures PPO v2 training needs a positive trailing activation threshold")

    reward = config.get("reward")
    if not isinstance(reward, dict) or not all(
        isinstance(value, (int, float)) and math.isfinite(value) and value >= 0
        for value in reward.values()
    ):
        raise ValueError("futures PPO v2 reward settings must be finite and non-negative")
    return config


def engine_config_from_futures_v2_config(config: dict[str, Any]) -> EngineConfig:
    """Build an engine from a validated v2 configuration."""
    values = dict(config["engine"])
    for name in ("sl_atr_bounds", "tp_rr_bounds", "trailing_gap_r_bounds", "min_entry_momentum_atr"):
        if name in values:
            values[name] = tuple(values[name])
    return EngineConfig(**values)


def futures_v2_engine_config(path: str | Path | None = None) -> EngineConfig:
    """Build the v2 engine config while leaving legacy defaults untouched."""
    return engine_config_from_futures_v2_config(load_futures_v2_config(path))


def market_context_vector(
    *,
    open_price: float,
    high: float,
    low: float,
    close: float,
    atr: float,
    volume: float,
    oi: float,
    oi_change: float,
) -> np.ndarray:
    """Encode sampled OHLC, volume and OI using ATR-relative/finite values."""
    numbers = (open_price, high, low, close, atr, volume, oi, oi_change)
    if not all(math.isfinite(float(value)) for value in numbers):
        raise ValueError("market context values must be finite")
    if min(open_price, high, low, close, atr) <= 0 or volume < 0 or oi < 0:
        raise ValueError("prices, ATR, volume and OI must be non-negative and prices positive")
    if high < max(open_price, low, close) or low > min(open_price, high, close):
        raise ValueError("sample OHLC values are inconsistent")
    scale = max(float(atr), 1e-9)
    return np.asarray(
        [
            (open_price - close) / scale,
            (high - close) / scale,
            (low - close) / scale,
            (high - low) / scale,
            math.log1p(volume),
            math.log1p(oi),
            math.copysign(math.log1p(abs(oi_change)), oi_change) if oi_change else 0.0,
        ],
        dtype=np.float32,
    )


class RollingFeatureScaler:
    """Normalize each sample using only earlier samples in a bounded window."""

    def __init__(
        self,
        window_size: int = 300,
        min_samples: int = 20,
        epsilon: float = 1e-6,
        *,
        feature_names: Sequence[str] = MARKET_CONTEXT_FEATURE_NAMES,
    ):
        if window_size < 1 or min_samples < 1 or min_samples > window_size:
            raise ValueError("scaler window/min_samples must satisfy 1 <= min_samples <= window_size")
        if not math.isfinite(epsilon) or epsilon <= 0:
            raise ValueError("scaler epsilon must be finite and positive")
        self.window_size = int(window_size)
        self.min_samples = int(min_samples)
        self.epsilon = float(epsilon)
        self.feature_names = tuple(feature_names)
        if not self.feature_names:
            raise ValueError("scaler needs at least one feature name")
        self._values: deque[np.ndarray] = deque(maxlen=self.window_size)

    def transform_then_update(self, values: Sequence[float]) -> np.ndarray:
        current = np.asarray(values, dtype=np.float64).reshape(-1)
        if current.size != len(self.feature_names) or not np.all(np.isfinite(current)):
            raise ValueError("scaler input must be finite and match its feature count")
        if len(self._values) >= self.min_samples:
            history = np.vstack(self._values)
            mean = np.mean(history, axis=0)
            scale = np.maximum(np.std(history, axis=0), self.epsilon)
            transformed = np.clip((current - mean) / scale, -10.0, 10.0)
        else:
            transformed = np.zeros_like(current)
        self._values.append(current.copy())
        return transformed.astype(np.float32)

    def reset(self, state: dict[str, Any] | None = None) -> None:
        self._values.clear()
        if state is not None:
            self.load_state_dict(state)

    def state_dict(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "window_size": self.window_size,
            "min_samples": self.min_samples,
            "epsilon": self.epsilon,
            "feature_names": list(self.feature_names),
            "values": [row.tolist() for row in self._values],
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if (
            state.get("schema_version") != 1
            or state.get("window_size") != self.window_size
            or state.get("min_samples") != self.min_samples
            or tuple(state.get("feature_names", ())) != self.feature_names
            or not math.isclose(float(state.get("epsilon", -1)), self.epsilon)
        ):
            raise ValueError("scaler state is incompatible with this feature/config version")
        values = state.get("values")
        if not isinstance(values, list) or len(values) > self.window_size:
            raise ValueError("scaler state has invalid rolling values")
        loaded: list[np.ndarray] = []
        for row in values:
            vector = np.asarray(row, dtype=np.float64).reshape(-1)
            if vector.size != len(self.feature_names) or not np.all(np.isfinite(vector)):
                raise ValueError("scaler state contains invalid feature values")
            loaded.append(vector)
        self._values.clear()
        self._values.extend(loaded)


class TickFeatureBuilder:
    """Rolling multi-timeframe tick features, expressed in ATR units."""

    def __init__(self) -> None:
        self._prices: deque[float] = deque(maxlen=max(MOMENTUM_WINDOWS + VOLATILITY_WINDOWS) + 1)
        self._ema_fast: float | None = None
        self._ema_slow: float | None = None
        self._market_context = np.zeros(len(MARKET_CONTEXT_FEATURE_NAMES), dtype=np.float32)

    def reset(self) -> None:
        self._prices.clear()
        self._ema_fast = self._ema_slow = None
        self._market_context.fill(0.0)

    def update(self, price: float, market_context: Sequence[float] | None = None) -> None:
        price = float(price)
        self._prices.append(price)
        if market_context is not None:
            context = np.asarray(market_context, dtype=np.float32).reshape(-1)
            if context.size != len(MARKET_CONTEXT_FEATURE_NAMES) or not np.all(np.isfinite(context)):
                raise ValueError("market_context must match the v2 market feature schema")
            self._market_context = context.copy()
        if self._ema_fast is None:
            self._ema_fast = self._ema_slow = price
            return
        self._ema_fast += (price - self._ema_fast) * 2.0 / (_EMA_FAST + 1)
        self._ema_slow += (price - self._ema_slow) * 2.0 / (_EMA_SLOW + 1)

    def momentum_atr(self, atr: float) -> tuple[float, ...]:
        """Signed momentum per MOMENTUM_WINDOWS in ATR units."""
        atr = max(float(atr), 1e-9)
        prices = np.fromiter(self._prices, dtype=float)
        return tuple(
            float((prices[-1] - prices[max(0, len(prices) - 1 - w)]) / atr)
            for w in MOMENTUM_WINDOWS
        )

    @property
    def sample_count(self) -> int:
        return len(self._prices)

    def observation(
        self,
        atr: float,
        engine: "TradeEngine",
        *,
        include_trail_active: bool = False,
    ) -> np.ndarray:
        if not self._prices:
            raise RuntimeError("update() must be called before observation()")
        atr = max(float(atr), 1e-9)
        prices = np.fromiter(self._prices, dtype=float)
        price = prices[-1]
        features: list[float] = []
        for window in MOMENTUM_WINDOWS:
            features.append((price - prices[max(0, len(prices) - 1 - window)]) / atr)
        for window in VOLATILITY_WINDOWS:
            diffs = np.diff(prices[-(window + 1):])
            features.append(float(np.std(diffs)) / atr if diffs.size >= 2 else 0.0)
        features += [
            (price - prices.max()) / atr,
            (price - prices.min()) / atr,
            (price - self._ema_fast) / atr,
            (price - self._ema_slow) / atr,
            atr / max(price, 1e-9),
        ]
        features += engine.state_features(price, atr)
        if include_trail_active:
            features.extend(self._market_context.tolist())
            features.extend((engine.trail_gap_r, float(engine.trail_active)))
        return np.clip(
            np.nan_to_num(np.asarray(features, dtype=np.float32), nan=0.0), -1e4, 1e4
        )


class TradeEngine:
    """Tick-by-tick paper position with adaptive SL, TP and trailing stop.

    The agent may enter either side, exit on demand, tighten the stop, extend
    the target and tune the trailing gap. Stops only ever tighten and targets
    only ever extend, so the agent cannot dodge a loss by loosening risk or
    cut winners by pulling the target in (it can still exit explicitly).
    """

    def __init__(self, config: EngineConfig | None = None) -> None:
        self.config = config or EngineConfig()
        self.reset()

    def reset(self) -> None:
        self.side = FLAT
        self.entry = self.sl = self.tp = self.risk = self.best = 0.0
        self.tp_rr = self.trail_gap_r = 0.0
        self.hold_ticks = 0
        self.trail_active = False
        self.reversal_streak = 0

    def state_features(self, price: float, atr: float) -> list[float]:
        if self.side == FLAT:
            return [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        favorable = self.side * (self.best - self.entry)
        return [
            0.0,
            float(self.side == LONG),
            float(self.side == SHORT),
            self.side * (price - self.entry) / self.risk,
            self.side * (price - self.sl) / atr,
            self.side * (self.tp - price) / atr,
            favorable / self.risk,
            self.hold_ticks / 500.0,
            self.tp_rr,
        ]

    def step(
        self,
        price: float,
        atr: float,
        action: Sequence[float],
        *,
        allow_entry: bool = True,
        momentum: Sequence[float] | None = None,
    ) -> list[dict[str, Any]]:
        """Process one tick. Returns entry/exit events (at most one per tick).

        ``momentum`` (from ``TickFeatureBuilder.momentum_atr``) gates entries:
        a trade is taken only if every window supports its direction. Pass None
        to skip the gate.
        """
        price = float(price)
        cfg = self.config
        if cfg.confirmed_reversal_exit and momentum is None:
            raise ValueError("confirmed reversal exit requires momentum")
        intent, sl_mult, tp_rr, trail_gap = map_action(
            action,
            sl_atr_bounds=cfg.sl_atr_bounds,
            tp_rr_bounds=cfg.tp_rr_bounds,
            trailing_gap_r_bounds=cfg.trailing_gap_r_bounds,
        )
        if self.side != FLAT:
            self.hold_ticks += 1
            protective_events = self.check_price(price)
            if protective_events:
                return protective_events
            if cfg.confirmed_reversal_exit:
                if intent == -self.side and self._momentum_supports(intent, momentum):
                    self.reversal_streak += 1
                else:
                    self.reversal_streak = 0
                if self.reversal_streak >= cfg.reversal_confirmation_count:
                    return [self._close(price, "policy_exit")]
            elif intent == -self.side:
                return [self._close(price, "policy_exit")]
            if cfg.trailing_enabled:
                candidate_sl = self.entry - self.side * sl_mult * atr
                self._ratchet_stop(candidate_sl)
            if tp_rr > self.tp_rr:
                self.tp_rr = tp_rr
                self.tp = self.entry + self.side * tp_rr * self.risk
            self.trail_gap_r = trail_gap
            self._tighten_trailing()
            return []
        if allow_entry and intent != FLAT and self._momentum_supports(intent, momentum):
            return [self._open(intent, price, atr, sl_mult, tp_rr, trail_gap)]
        return []

    def check_price(self, price: float) -> list[dict[str, Any]]:
        """Apply open-position stops/targets to every valid raw tick, without a policy action."""
        price = float(price)
        if not math.isfinite(price) or price <= 0:
            raise ValueError("price must be finite and positive")
        if self.side == FLAT:
            return []
        self.best = max(self.best, price) if self.side == LONG else min(self.best, price)
        self._tighten_trailing()
        if self.side * (price - self.sl) <= 0:
            reason = "trailing_stop" if self.trail_active else "stop_loss"
            return [self._close(price, reason)]
        if self.side * (price - self.tp) >= 0:
            return [self._close(price, "take_profit")]
        return []

    def _ratchet_stop(self, candidate: float) -> None:
        self.sl = max(self.sl, candidate) if self.side == LONG else min(self.sl, candidate)

    def _momentum_supports(self, side: int, momentum: Sequence[float] | None) -> bool:
        if momentum is None:
            return True
        thresholds = self.config.min_entry_momentum_atr
        return len(momentum) >= len(thresholds) and all(
            side * float(m) >= threshold
            for m, threshold in zip(momentum[:len(thresholds)], thresholds)
        )

    def force_close(self, price: float, reason: str) -> list[dict[str, Any]]:
        return [self._close(float(price), reason)] if self.side != FLAT else []

    def _tighten_trailing(self) -> None:
        cfg = self.config
        if (
            not cfg.trailing_enabled
            or self.side == FLAT
            or self.side * (self.best - self.entry)
            < (
                cfg.trail_activation_r * self.risk
                if cfg.trail_activation_r is not None
                else cfg.trail_activation_points
            )
        ):
            return
        self.trail_active = True
        # Breakeven floor (never beyond the best price) plus the gap-based trail;
        # the stop only ever ratchets in the favorable direction.
        breakeven = self.entry + self.side * cfg.trail_breakeven_buffer_points
        breakeven = min(breakeven, self.best) if self.side == LONG else max(breakeven, self.best)
        trail = self.best - self.side * self.trail_gap_r * self.risk
        level = max(breakeven, trail) if self.side == LONG else min(breakeven, trail)
        self._ratchet_stop(level)

    def _open(self, side: int, price: float, atr: float, sl_mult: float, tp_rr: float, trail_gap: float) -> dict[str, Any]:
        self.side = side
        self.entry = price + side * self.config.slippage_points
        self.risk = max(sl_mult * atr, self.config.min_risk_points)
        self.sl = self.entry - side * self.risk
        self.tp_rr = tp_rr
        self.tp = self.entry + side * tp_rr * self.risk
        self.best = price
        self.trail_gap_r = trail_gap
        self.hold_ticks = 0
        self.trail_active = False
        return {
            "type": "entry", "side": SIDE_NAMES[side], "signal_price": price,
            "entry_price": self.entry, "stop_loss": self.sl, "take_profit": self.tp,
            "risk_points": self.risk, "target_rr": tp_rr, "atr": atr,
            "trail_active": self.trail_active,
        }

    def _close(self, price: float, reason: str) -> dict[str, Any]:
        fill = price - self.side * self.config.slippage_points
        pnl_points = self.side * (fill - self.entry) - self.config.cost_points
        event = {
            "type": "exit", "side": SIDE_NAMES[self.side], "reason": reason,
            "signal_price": price, "exit_price": fill, "entry_price": self.entry,
            "stop_loss": self.sl, "take_profit": self.tp, "risk_points": self.risk,
            "pnl_points": pnl_points, "pnl_r": pnl_points / self.risk,
            "max_favorable_r": self.side * (self.best - self.entry) / self.risk,
            "hold_ticks": self.hold_ticks,
            "trail_active": self.trail_active,
        }
        self.reset()
        return event