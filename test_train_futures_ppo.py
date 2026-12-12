import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from crude_tick_env import CrudeTradingEnv, TradingRewardConfig, shape_trade_reward
from crude_tick_policy import (
    EngineConfig,
    MARKET_CONTEXT_FEATURE_NAMES,
    RollingFeatureScaler,
    TradeEngine,
    futures_v2_engine_config,
    load_futures_v2_config,
    map_action,
)
from ppo_futures_sheet import HEADERS, V2_HEADERS, V2_WORKSHEET_TITLE, WORKSHEET_TITLE
from train_futures_ppo import (
    build_episodes,
    evaluate,
    load_csv_rows,
    load_sheet_rows,
    _recent_rows,
    run,
    split_days,
)


def samples(days=20, samples_per_day=125):
    start = datetime(2026, 9, 1, 10, 0, tzinfo=timezone(timedelta(hours=5, minutes=30)))
    return [
        {
            "Timestamp": (start + timedelta(days=day, seconds=10 * tick)).isoformat(),
            "Price": str(8000 + tick * (0.2 if day % 2 == 0 else -0.2)),
            "ATR": str(10 + tick / 100),
            "Token": "token",
            "Session ID": f"session-{day}",
        }
        for day in range(days)
        for tick in range(samples_per_day)
    ]


def test_loader_deduplicates_and_splits_by_whole_dates():
    rows = samples()
    rows.insert(1, rows[0].copy())
    episodes, counts = build_episodes(rows)
    train, holdout, train_days, holdout_days = split_days(episodes, 0.2)
    assert counts["duplicates"] == 1
    assert len(episodes) == 20
    assert len(train) == 16 and len(holdout) == 4
    assert max(train_days) < min(holdout_days)
    assert train[0][1][0] == 10 and train[0][1][-1] == pytest.approx(11.24)


def test_sheet_auto_mode_falls_back_until_v2_has_enough_usable_days(monkeypatch):
    import sheets_logger

    legacy_row = samples(days=1, samples_per_day=1)[0]
    legacy_values = [HEADERS, [legacy_row[name] for name in HEADERS]]
    v2_row = {
        **legacy_row,
        "Open": legacy_row["Price"],
        "High": str(float(legacy_row["Price"]) + 1),
        "Low": str(float(legacy_row["Price"]) - 1),
        "Close": legacy_row["Price"],
        "Volume": "10",
        "OI": "1000",
        "OI_change": "0",
        "Sample Seconds": "10",
        "Jump Flag": "FALSE",
        "Gap Flag": "FALSE",
    }
    v2_values = [V2_HEADERS, [v2_row[name] for name in V2_HEADERS]]

    class Sheet:
        def __init__(self, values):
            self.values = values

        def get_all_values(self):
            return self.values

    class Book:
        def worksheet(self, title):
            if title == V2_WORKSHEET_TITLE:
                return Sheet(v2_values)
            if title == WORKSHEET_TITLE:
                return Sheet(legacy_values)
            raise AssertionError(title)

    monkeypatch.setattr(
        sheets_logger,
        "get_gspread_client",
        lambda: SimpleNamespace(open=lambda _name: Book()),
    )

    rows = load_sheet_rows()

    assert rows == [legacy_row]


def test_training_window_defaults_to_latest_calendar_month():
    rows = samples(days=40, samples_per_day=1)

    recent = _recent_rows(rows, 30)

    assert len(recent) == 30
    assert recent[0]["Timestamp"].startswith("2026-09-11")
    assert recent[-1]["Timestamp"].startswith("2026-10-10")


def test_rolling_scaler_transforms_before_updating_and_round_trips_state():
    scaler = RollingFeatureScaler(window_size=3, min_samples=2)
    first = np.ones(len(MARKET_CONTEXT_FEATURE_NAMES))
    second = first * 3
    current = first * 100

    assert np.all(scaler.transform_then_update(first) == 0)
    assert np.all(scaler.transform_then_update(second) == 0)
    transformed = scaler.transform_then_update(current)
    assert transformed == pytest.approx(np.full(len(first), 10.0))

    restored = RollingFeatureScaler(window_size=3, min_samples=2)
    restored.load_state_dict(scaler.state_dict())
    following = first * 101
    assert restored.transform_then_update(following) == pytest.approx(
        scaler.transform_then_update(following)
    )


def test_v2_samples_build_market_context_and_legacy_rows_fall_back():
    rows = samples(days=10, samples_per_day=125)
    for index, row in enumerate(rows):
        close = float(row["Price"])
        row.update(
            {
                "Open": str(close - 0.1),
                "High": str(close + 0.4),
                "Low": str(close - 0.3),
                "Close": str(close),
                "Volume": str(100 + index),
                "OI": str(5000 + index),
                "OI_change": "1",
            }
        )
    episodes, counts, snapshots = build_episodes(rows, include_scaler_snapshots=True)
    assert counts["v2_feature_rows"] == len(rows)
    assert counts.get("legacy_fallback_rows", 0) == 0
    assert episodes[0][3].shape == (125, len(MARKET_CONTEXT_FEATURE_NAMES))
    assert episodes[0][3][-1].any()
    assert snapshots["2026-09-10"]["values"]

    legacy_episodes, legacy_counts = build_episodes(samples(days=10))
    assert legacy_counts["legacy_fallback_rows"] == 1250
    assert legacy_episodes[0][3].shape == (125, len(MARKET_CONTEXT_FEATURE_NAMES))
    assert np.all(legacy_episodes[0][3] == 0)


def test_training_excludes_v2_gap_and_jump_quality_rows():
    rows = samples(days=10, samples_per_day=125)
    for row in rows:
        close = float(row["Price"])
        row.update(
            {
                "Open": str(close),
                "High": str(close + 0.5),
                "Low": str(close - 0.5),
                "Close": str(close),
                "Volume": "10",
                "OI": "1000",
                "OI_change": "0",
                "Jump Flag": "FALSE",
                "Gap Flag": "FALSE",
            }
        )
    rows[62]["Jump Flag"] = "TRUE"
    rows[125]["Gap Flag"] = "true"

    episodes, counts = build_episodes(rows)

    assert counts["jump_rows_skipped"] == 1
    assert counts["gap_rows_skipped"] == 1
    assert "2026-09-01" not in {episode[0] for episode in episodes}
    assert "2026-09-02" in {episode[0] for episode in episodes}
    assert len(episodes) == 9


def test_segments_split_on_gaps_restart_token_and_missing_atr():
    rows = samples(days=1, samples_per_day=500)
    for i, row in enumerate(rows):
        if i >= 250:
            row["Session ID"] = "restart"
        if i == 125:
            row["ATR"] = ""
    episodes, counts = build_episodes(rows)
    assert [len(prices) for _, prices, _, _ in episodes] == [125, 124, 250]
    assert counts["atr_not_ready"] == 1


@pytest.mark.parametrize("reason", ["gap", "token"])
def test_segments_split_on_long_gap_and_token_change(reason):
    rows = samples(days=1, samples_per_day=250)
    if reason == "gap":
        for row in rows[125:]:
            row["Timestamp"] = (datetime.fromisoformat(row["Timestamp"]) + timedelta(seconds=40)).isoformat()
    else:
        for row in rows[125:]:
            row["Token"] = "new-contract"
    episodes, _ = build_episodes(rows)
    assert [len(prices) for _, prices, _, _ in episodes] == [125, 125]


def test_conflicting_samples_and_insufficient_days_are_rejected():
    rows = samples(days=1)
    conflict = rows[0].copy()
    conflict["Price"] = "9000"
    with pytest.raises(ValueError, match="Conflicting"):
        build_episodes(rows + [conflict])
    episodes, _ = build_episodes(rows)
    with pytest.raises(ValueError, match="10 distinct"):
        split_days(episodes, 0.2)


def test_ten_days_meet_minimum_and_keep_chronological_holdout():
    episodes, _ = build_episodes(samples(days=10))
    train, holdout, train_days, holdout_days = split_days(episodes, 0.2)
    assert len(train) == 8 and len(holdout) == 2
    assert max(train_days) < min(holdout_days)


def test_per_sample_atr_drives_observation_and_entry():
    prices = np.linspace(100, 103, 8)
    atr = np.arange(1, 9, dtype=float)
    env = CrudeTradingEnv([(prices, atr)], warmup_ticks=2)
    obs, _ = env.reset(seed=0)
    assert obs[9] == pytest.approx(atr[0] / prices[0])
    env.step(np.array([0.5, 0, 0, 0], dtype=np.float32))
    obs, _, _, _, info = env.step(np.array([1, 0, 0, 0], dtype=np.float32))
    assert obs[9] == pytest.approx(atr[2] / prices[2])
    assert info["events"][0]["atr"] == pytest.approx(atr[2])


def test_default_action_mapping_uses_intraday_risk_ranges():
    assert map_action([0, 0, 0, 0]) == (-1, 0.8, 1.0, 0.5)
    assert map_action([1, 1, 1, 1]) == (1, 1.8, 2.0, 1.0)


def test_futures_v2_config_uses_atr_rr_and_enables_trailing():
    saved = load_futures_v2_config()
    engine_config = futures_v2_engine_config()
    assert saved["model_directory"] == "models/ppo_futures_v2"
    assert engine_config.tp_rr_bounds == pytest.approx((1.1, 1.3))
    assert engine_config.trailing_enabled
    assert engine_config.cost_points == pytest.approx(0.5)
    assert engine_config.slippage_points == pytest.approx(0.25)

    engine = TradeEngine(
        EngineConfig(**{**engine_config.__dict__, "min_entry_momentum_atr": ()})
    )
    entry = engine.step(100.0, 10.0, [1.0, 0.0, 0.0, 0.0], momentum=())[0]
    assert entry["risk_points"] == pytest.approx(8.0)
    assert entry["target_rr"] == pytest.approx(1.1)
    assert entry["take_profit"] - entry["entry_price"] == pytest.approx(
        entry["risk_points"] * entry["target_rr"]
    )
    exit_event = engine.force_close(103.0, "test_close")[0]
    assert exit_event["pnl_points"] == pytest.approx(2.0)
    assert exit_event["pnl_r"] == pytest.approx(0.25)


def test_v2_observation_includes_trail_active_and_reward_locks_net_profit():
    engine_config = futures_v2_engine_config()
    engine_config = EngineConfig(
        **{
            **engine_config.__dict__,
            "min_entry_momentum_atr": (),
            "trail_activation_r": 0.05,
            "trail_breakeven_buffer_points": 0.1,
        }
    )
    env = CrudeTradingEnv(
        [([100.0, 100.0, 101.0, 100.8], 10.0)],
        engine_config=engine_config,
        warmup_ticks=1,
        observation_version="v2",
    )
    observation, _ = env.reset()
    assert env.observation_space.contains(observation)
    assert observation[-2] == 0.0
    assert observation[-1] == 0.0
    long = np.asarray([1.0, 0.0, 0.0, 1.0], dtype=np.float32)
    env.step(long)
    observation, _, terminated, _, info = env.step(long)
    assert not terminated
    assert observation[-3] == pytest.approx(1.0)
    assert observation[-2] == 1.0
    assert observation[-1] == 0.0
    assert info["events"] == []

    config = TradingRewardConfig(profit_lock_bonus=0.2)
    locked_win = {"pnl_r": 0.5, "reason": "trailing_stop", "trail_active": True, "hold_ticks": 12}
    unprotected_win = {"pnl_r": 0.5, "reason": "episode_end", "trail_active": False, "hold_ticks": 12}
    assert shape_trade_reward(locked_win, config) == pytest.approx(0.7)
    assert shape_trade_reward(unprotected_win, config) == pytest.approx(0.5)


@pytest.mark.parametrize(
    ("side", "activation_price", "next_price", "direction"),
    [(1, 106.5, 108.0, 1), (-1, 93.5, 92.0, -1)],
)
def test_v2_trailing_stop_ratchets_and_cannot_loosen(
    side, activation_price, next_price, direction
):
    base = futures_v2_engine_config()
    engine = EngineConfig(
        **{**base.__dict__, "min_entry_momentum_atr": ()}
    )
    trade = TradeEngine(engine)
    entry_action = [1.0 if side > 0 else 0.0, 0.0, 0.0, 0.0]
    momentum = ()
    trade.step(100.0, 10.0, entry_action, momentum=momentum)
    trail_action = [0.5, 0.0, 0.0, 0.0]
    trade.step(activation_price, 10.0, trail_action, momentum=momentum)
    assert trade.trail_active
    first_stop = trade.sl

    widen_action = [0.5, 0.0, 0.0, 1.0]
    trade.step(next_price, 10.0, widen_action, momentum=momentum)
    assert direction * (trade.sl - first_stop) >= 0.0


def test_flat_reward_and_entry_cost_are_applied_once():
    env = CrudeTradingEnv(
        [([100, 100, 100, 100], 10)],
        engine_config=EngineConfig(min_entry_momentum_atr=(), trailing_enabled=False),
        reward_config=TradingRewardConfig(idle_reward=0.01, entry_cost_penalty=0.05),
        warmup_ticks=1,
    )
    env.reset()

    _, flat_reward, _, _, flat_info = env.step(np.array([0.5, 0, 0, 0]))
    assert flat_reward == pytest.approx(0.01)
    assert not flat_info["events"]

    _, entry_reward, _, _, entry_info = env.step(np.array([1, 0, 0, 0]))
    assert entry_info["events"][0]["type"] == "entry"
    assert entry_reward == pytest.approx(-0.05)


@pytest.mark.parametrize("side", [1, -1])
@pytest.mark.parametrize("case", ["aligned", "price", "ema", "equal"])
def test_ema_filter_requires_both_strict_alignment_conditions(side, case):
    if case == "aligned":
        prices = [100] + [100 + side * 0.1 * i for i in range(1, 102)]
    elif case == "price":
        prices = [100] + [100 + side * 10] * 100 + [100 + side * 6]
    elif case == "ema":
        prices = [100] + [100 - side * 10] * 100 + [100 - side * 6]
    else:
        prices = [100] * 102
    prices.append(prices[-1])
    env = CrudeTradingEnv(
        [(prices, 100)], warmup_ticks=1, ema_trend_filter=True, ema_min_sep_atr=0,
        engine_config=EngineConfig(min_entry_momentum_atr=(), trailing_enabled=False),
    )
    env.reset()
    for _ in range(100):
        env.step(np.array([0.5, 0, 0, 0]))
    _, reward, _, _, info = env.step(np.array([1 if side == 1 else 0, 0, 0, 0]))
    assert bool(info["events"]) == (case == "aligned")
    if case != "aligned":
        assert reward == pytest.approx(env.reward_config.idle_reward)


def test_ema_filter_is_causal_and_resets_per_episode():
    episodes = [([100, 110, 108, future], 100) for future in (50, 500)]
    env = CrudeTradingEnv(episodes, warmup_ticks=1, ema_trend_filter=True)
    observed = []
    for index in (0, 1, 0):
        env.reset(options={"episode_index": index})
        env.step(np.array([0.5, 0, 0, 0]))
        env.step(np.array([0.5, 0, 0, 0]))
        observed.append((env._ema_90, env._ema_300))
    expected = tuple(
        100 + (10 * (2 / (span + 1))) * (1 - 2 / (span + 1))
        + 8 * (2 / (span + 1))
        for span in (90, 300)
    )
    for values in observed:
        assert values == pytest.approx(expected)


@pytest.mark.parametrize("side", [1, -1])
def test_ema_filter_is_disabled_by_default(side):
    env = CrudeTradingEnv(
        [([100, 100, 100], 100)], warmup_ticks=1,
        engine_config=EngineConfig(min_entry_momentum_atr=(), trailing_enabled=False),
    )
    env.reset()
    action = np.array([1 if side == 1 else 0, 0, 0, 0])
    assert env.step(action)[4]["events"][0]["type"] == "entry"


@pytest.mark.parametrize("side", [1, -1])
@pytest.mark.parametrize(("atr_factor", "allowed"), [(0.999, True), (1.0, True), (1.001, False)])
def test_ema_minimum_separation_uses_current_atr_and_includes_boundary(side, atr_factor, allowed):
    first, second = 100.0, 100.0 + side * 10
    fast = first + (second - first) * 2.0 / 91
    slow = first + (second - first) * 2.0 / 301
    boundary_atr = abs(fast - slow) / 0.5
    env = CrudeTradingEnv(
        [([first, second, second], [100, boundary_atr * atr_factor, 100])],
        warmup_ticks=1, ema_trend_filter=True,
        engine_config=EngineConfig(min_entry_momentum_atr=(), trailing_enabled=False),
    )
    env.reset()
    _, reward, _, _, info = env.step(np.array([1 if side == 1 else 0, 0, 0, 0]))
    assert bool(info["events"]) is allowed
    if not allowed:
        assert reward == pytest.approx(env.reward_config.idle_reward)


@pytest.mark.parametrize("side", [1, -1])
def test_ema_filter_rejects_flat_ema_slope_even_with_price_and_separation_aligned(side):
    first, second = 100.0, 100.0 + side * 10
    fast = first + (second - first) * 2.0 / 91
    third = np.nextafter(fast, np.inf if side == 1 else -np.inf)
    env = CrudeTradingEnv(
        [([first, second, third, third], 0.1)],
        warmup_ticks=1, ema_trend_filter=True,
        engine_config=EngineConfig(min_entry_momentum_atr=(), trailing_enabled=False),
    )
    env.reset()
    env.step(np.array([0.5, 0, 0, 0]))
    prev_fast = env._ema_90
    _, _, _, _, info = env.step(np.array([1 if side == 1 else 0, 0, 0, 0]))
    assert side * (third - env._ema_90) > 0
    assert side * (env._ema_90 - env._ema_300) >= 0.5 * 0.1
    assert env._ema_90 == prev_fast
    assert info["events"] == []


@pytest.mark.parametrize("value", [-0.1, float("nan"), float("inf")])
def test_ema_minimum_separation_rejects_invalid_values(value):
    with pytest.raises(ValueError, match="ema_min_sep_atr"):
        CrudeTradingEnv([([100, 101, 102], 1)], warmup_ticks=1, ema_min_sep_atr=value)


@pytest.mark.parametrize("side", [1, -1])
def test_ema_separation_change_does_not_close_open_position(side):
    price = 100 + side * 10
    env = CrudeTradingEnv(
        [([100, price, price, price], [0.1, 0.1, 100, 100])],
        warmup_ticks=1, ema_trend_filter=True,
        engine_config=EngineConfig(min_entry_momentum_atr=(), trailing_enabled=False),
    )
    env.reset()
    action = np.array([1 if side == 1 else 0, 0, 0, 0])
    assert env.step(action)[4]["events"][0]["type"] == "entry"
    assert env.step(action)[4]["events"] == []
    assert abs(env._ema_90 - env._ema_300) < 0.5 * 100
    assert env._engine.side == side


@pytest.mark.parametrize("side", [1, -1])
def test_ema_cross_does_not_close_open_position(side):
    prices = [100, 100 + side, 100 - side, 100 - side * 2, 100 - side * 3]
    env = CrudeTradingEnv(
        [(prices, 100)], warmup_ticks=1, ema_trend_filter=True, ema_min_sep_atr=0,
        engine_config=EngineConfig(min_entry_momentum_atr=(), trailing_enabled=False),
    )
    env.reset()
    action = np.array([1 if side == 1 else 0, 0, 0, 0])
    assert env.step(action)[4]["events"][0]["type"] == "entry"
    assert env.step(action)[4]["events"] == []
    assert side * (env._ema_90 - env._ema_300) < 0
    assert env.step(action)[4]["events"] == []


@pytest.mark.parametrize("side", [1, -1])
def test_ema_filter_does_not_block_confirmed_reversal_exit(side):
    prices = [100, 100 + side * 10, 100 + side * 9, 100 + side * 8, 100 + side * 7]
    env = CrudeTradingEnv(
        [(prices, 100)], warmup_ticks=1, ema_trend_filter=True, ema_min_sep_atr=0,
        engine_config=EngineConfig(
            min_entry_momentum_atr=(), trailing_enabled=False, confirmed_reversal_exit=True,
        ),
    )
    env.reset()
    entry = np.array([1 if side == 1 else 0, 0, 0, 0])
    opposite = np.array([0 if side == 1 else 1, 0, 0, 0])
    assert env.step(entry)[4]["events"][0]["type"] == "entry"
    assert env.step(opposite)[4]["events"] == []
    info = env.step(opposite)[4]
    assert side * (env._ema_90 - env._ema_300) > 0
    assert info["events"][0]["reason"] == "policy_exit"


@pytest.mark.parametrize("side", [1, -1])
def test_confirmed_reversal_requires_consecutive_signals_and_momentum(side):
    engine = TradeEngine(EngineConfig(confirmed_reversal_exit=True, trailing_enabled=False))
    entry = [1.0 if side == 1 else 0.0, 0, 1, 0]
    opposite = [0.0 if side == 1 else 1.0, 0, 1, 0]
    confirmed = (-side, -side)
    engine.step(100, 10, entry, momentum=(side, side))
    assert engine.step(100, 10, opposite, momentum=confirmed) == []
    assert engine.reversal_streak == 1
    assert engine.step(100, 10, opposite, momentum=(side, side)) == []
    assert engine.reversal_streak == 0
    assert engine.step(100, 10, opposite, momentum=confirmed) == []
    event = engine.step(100, 10, opposite, momentum=confirmed)[0]
    assert event["reason"] == "policy_exit"
    assert engine.reversal_streak == 0


@pytest.mark.parametrize(
    ("exit_price", "reason"), [(90, "stop_loss"), (140, "take_profit")]
)
def test_confirmed_reversal_keeps_stop_and_target_active(exit_price, reason):
    engine = TradeEngine(EngineConfig(confirmed_reversal_exit=True, trailing_enabled=False))
    engine.step(100, 10, [1, 0, 1, 0], momentum=(1, 1))
    engine.step(100, 10, [0, 0, 1, 0], momentum=(-1, -1))
    event = engine.step(exit_price, 10, [0, 0, 1, 0], momentum=(-1, -1))[0]
    assert event["reason"] == reason


def test_futures_observation_exposes_pending_reversal_and_episode_closes():
    config = EngineConfig(confirmed_reversal_exit=True, trailing_enabled=False)
    env = CrudeTradingEnv([([100, 101, 102, 100, 99, 98, 98], 10)], engine_config=config, warmup_ticks=2)
    obs, _ = env.reset()
    assert env.observation_space.contains(obs)
    assert obs[-1] == 0
    long = np.array([1, 0, 1, 0], dtype=np.float32)
    short = np.array([0, 0, 1, 0], dtype=np.float32)
    env.step(long)
    env.step(long)
    env.step(short)
    obs, _, _, _, info = env.step(short)
    assert not info["events"] and obs[-1] == pytest.approx(0.5)
    obs, _, _, _, info = env.step(short)
    assert info["events"][0]["reason"] == "policy_exit"
    assert obs[-1] == 0 and env.observation_space.contains(obs)

    env = CrudeTradingEnv([([100, 101, 102, 103], 10)], engine_config=config, warmup_ticks=2)
    env.reset()
    env.step(long)
    env.step(long)
    _, _, done, _, info = env.step(long)
    assert done and info["events"][0]["reason"] == "episode_end"


def test_confirmed_reversal_requires_momentum():
    engine = TradeEngine(EngineConfig(confirmed_reversal_exit=True))
    with pytest.raises(ValueError, match="requires momentum"):
        engine.step(100, 10, [1, 0, 1, 0])


@pytest.mark.parametrize("side", [1, -1])
def test_three_reversal_confirmations_reset_and_exit(side):
    engine = TradeEngine(EngineConfig(
        confirmed_reversal_exit=True, reversal_confirmation_count=3, trailing_enabled=False,
    ))
    entry = [1.0 if side == 1 else 0.0, 0, 1, 0]
    opposite = [0.0 if side == 1 else 1.0, 0, 1, 0]
    engine.step(100, 10, entry, momentum=(side, side))
    for _ in range(2):
        assert engine.step(100, 10, opposite, momentum=(-side, -side)) == []
    assert engine.reversal_streak == 2
    assert engine.step(100, 10, opposite, momentum=(side, side)) == []
    assert engine.reversal_streak == 0
    for _ in range(2):
        assert engine.step(100, 10, opposite, momentum=(-side, -side)) == []
    assert engine.step(100, 10, opposite, momentum=(-side, -side))[0]["reason"] == "policy_exit"


@pytest.mark.parametrize("value", [0, -1, 1.5, True])
def test_invalid_reversal_confirmation_count(value):
    with pytest.raises(ValueError, match="positive integer"):
        EngineConfig(reversal_confirmation_count=value)


def test_three_confirmation_observation_and_old_config_default(tmp_path):
    config = load_futures_v2_config()
    del config["engine"]["reversal_confirmation_count"]
    path = tmp_path / "legacy.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    assert futures_v2_engine_config(path).reversal_confirmation_count == 2
    config["engine"]["reversal_confirmation_count"] = 3
    config["engine"]["trailing_enabled"] = False
    path.write_text(json.dumps(config), encoding="utf-8")
    engine_config = futures_v2_engine_config(path)
    env = CrudeTradingEnv([([100, 101, 102, 103], 10)], engine_config=engine_config, warmup_ticks=1)
    env.reset()
    env._engine.reversal_streak = 2
    observation = env._observe()
    assert observation[-1] == pytest.approx(2 / 3)
    assert env.observation_space.contains(observation)


@pytest.mark.parametrize("side", [1, -1])
@pytest.mark.parametrize(
    ("move", "reason"), [(15, "take_profit"), (-10, "stop_loss"), (2, "episode_end")]
)
def test_locked_trade_ignores_opposite_signals_until_exit(side, move, reason):
    prices = [100, 100, 100, 100, 100, 100 + side * move]
    env = CrudeTradingEnv(
        [(prices, 10)], warmup_ticks=1, lock_until_sl_tp=True,
        engine_config=EngineConfig(
            trailing_enabled=True, confirmed_reversal_exit=True,
            min_entry_momentum_atr=(), trail_activation_points=0,
        ),
    )
    env.reset()
    entry = np.array([1 if side == 1 else 0, 0, 0, 0], dtype=np.float32)
    opposite = np.array([0 if side == 1 else 1, 0, 0, 0], dtype=np.float32)
    assert env.step(entry)[4]["events"][0]["type"] == "entry"
    for _ in range(3):
        assert env.step(opposite)[4]["events"] == []
    _, _, done, _, info = env.step(opposite)
    assert done
    assert [event["reason"] for event in info["events"]] == [reason]
    assert env.engine_config.trailing_enabled is False


def test_asymmetric_trade_shaping_is_opt_in_and_reason_specific():
    base = TradingRewardConfig()
    shaped = TradingRewardConfig(
        loss_multiplier=1.5, premature_exit_penalty=0.25, take_profit_bonus=0.5,
    )
    event = {"pnl_r": -0.5, "reason": "policy_exit", "hold_ticks": 20}
    assert shape_trade_reward(event, base) == pytest.approx(-0.5)
    assert shape_trade_reward(event, shaped) == pytest.approx(-1.0)
    event = {"pnl_r": 1.0, "reason": "take_profit", "hold_ticks": 20}
    assert shape_trade_reward(event, shaped) == pytest.approx(1.5)
    event["reason"] = "episode_end"
    assert shape_trade_reward(event, shaped) == pytest.approx(1.0)
    event = {"pnl_r": -1.0, "reason": "stop_loss", "hold_ticks": 1}
    assert shape_trade_reward(event, shaped) == pytest.approx(-2.5)
    with pytest.raises(ValueError, match="loss_multiplier"):
        TradingRewardConfig(loss_multiplier=0.9)
    with pytest.raises(ValueError, match="take_profit_bonus"):
        TradingRewardConfig(take_profit_bonus=float("nan"))


def test_evaluate_reports_sides_and_intents():
    episodes, _ = build_episodes(samples(days=2))
    env = CrudeTradingEnv([(p, a, context) for _, p, a, context in episodes], warmup_ticks=100, observation_version="v2")

    class Model:
        def predict(self, obs, deterministic):
            return np.array([1.0 if obs[0] >= 0 else 0.0, 0, 0, 0]), None

    result = evaluate(Model(), env)
    assert result["intents"]["LONG"] > 0 and result["intents"]["SHORT"] > 0
    assert result["sides"]["LONG"]["trades"] > 0
    assert result["sides"]["SHORT"]["trades"] > 0
    assert result["max_drawdown_points"] >= 0


def test_pipeline_saves_separate_candidate_and_refuses_overwrite(monkeypatch, tmp_path):
    import sys
    import train_futures_ppo

    evaluation_filters = []
    training_filters = []
    real_evaluate = evaluate

    def record_evaluate(model, env):
        evaluation_filters.append((env.ema_trend_filter, env.ema_min_sep_atr))
        return real_evaluate(model, env)

    class Model:
        def __init__(self, policy, env, verbose, seed, n_steps, batch_size):
            self.env = env
            self.num_timesteps = 0
            assert env.engine_config.confirmed_reversal_exit
            assert env.engine_config.trailing_enabled is (not env.lock_until_sl_tp)
            assert env.observation_version == "v2"
            training_filters.append((env.ema_trend_filter, env.ema_min_sep_atr))

        def learn(self, total_timesteps):
            assert total_timesteps == 100
            self.num_timesteps = total_timesteps

        def predict(self, obs, deterministic):
            return np.array([1.0 if obs[0] >= 0 else 0.0, 0, 0, 0]), None

        def save(self, path):
            from pathlib import Path
            Path(path + ".zip").write_text("test model", encoding="utf-8")

        @classmethod
        def load(cls, path):
            return SimpleNamespace(
                predict=lambda obs, deterministic: (
                    np.array([1.0 if obs[0] >= 0 else 0.0, 0, 0, 0]),
                    None,
                )
            )

    monkeypatch.setitem(sys.modules, "stable_baselines3", SimpleNamespace(PPO=Model))
    monkeypatch.setattr(train_futures_ppo, "evaluate", record_evaluate)
    path = tmp_path / "candidate"
    report = run(
        samples(), path, 100, 42, 0.2,
        baseline_model_path=tmp_path / "baseline.zip",
    )
    assert len(report["train_days"]) == 16 and len(report["holdout_days"]) == 4
    assert report["policy_exit"] == "two_consecutive_opposite_signals_with_opposite_momentum"
    assert report["ema_trend_filter"] is False
    assert report["ema_min_sep_atr"] == 0.5
    assert report["config_schema_version"] == 2
    assert report["observation_version"] == "v2"
    assert report["action_ranges"] == {
        "sl_atr": [0.8, 1.8],
        "target_rr": [1.1, 1.3],
        "trailing_gap_r": [0.5, 1.0],
    }
    assert report["cost_points"] == pytest.approx(0.5)
    assert report["slippage_points_per_fill"] == pytest.approx(0.25)
    assert report["flat_and_entry_rewards"] == {
        "idle_reward": 0.01, "idle_penalty": 0.0, "entry_cost_penalty": 0.05,
    }
    assert training_filters == [(False, 0.5)]
    assert evaluation_filters == [(False, 0.5), (False, 0.5)]
    assert report["reward_shaping"] == {
        "loss_multiplier": 1.25,
        "premature_exit_penalty": 0.1,
        "take_profit_bonus": 0.0,
        "profit_lock_bonus": 0.1,
        "target_rr": 1.2,
    }
    assert report["metrics"]["total_ticks"] == sum(report["metrics"]["intents"].values())
    assert 0 <= report["metrics"]["flat_intent_rate"] <= 1
    assert report["baseline_comparison"]["model"] == str(tmp_path / "baseline.zip")
    assert report["baseline_comparison"]["metrics"]["total_ticks"] == report["metrics"]["total_ticks"]
    assert path.with_suffix(".zip").exists()
    assert (tmp_path / "candidate_holdout_report.json").exists()
    assert (tmp_path / "candidate_scaler.json").exists()
    assert (tmp_path / "candidate_metadata.json").exists()
    assert (tmp_path / "candidate_config.json").exists()
    metadata = json.loads(
        (tmp_path / "candidate_metadata.json").read_text(encoding="utf-8")
    )
    assert metadata["config_file"] == "candidate_config.json"
    assert metadata["reversal_confirmation_count"] == 2
    with pytest.raises(FileExistsError):
        run(samples(), path, 100, 42, 0.2)
    experiment = run(
        samples(), tmp_path / "locked", 100, 42, 0.2,
        lock_until_sl_tp=True, loss_multiplier=1.5,
        premature_exit_penalty=0.25, take_profit_bonus=0.5,
        ema_trend_filter=True, ema_min_sep_atr=0.25,
    )
    assert experiment["policy_exit"] == "disabled"
    assert experiment["lock_until_sl_tp"] is True
    assert experiment["ema_trend_filter"] is True
    assert experiment["ema_min_sep_atr"] == 0.25
    assert evaluation_filters[-1] == (True, 0.25)
    assert training_filters == [(False, 0.5), (True, 0.25)]
    assert experiment["reward_shaping"] == {
        "loss_multiplier": 1.5, "premature_exit_penalty": 0.25,
        "take_profit_bonus": 0.5, "profit_lock_bonus": 0.1, "target_rr": 1.2,
    }
    assert "policy_exit" not in experiment["metrics"]["exit_reasons"]


def test_training_saves_three_confirmation_contract(monkeypatch, tmp_path):
    import sys

    class Model:
        def __init__(self, policy, env, verbose, seed, n_steps, batch_size):
            assert env.engine_config.reversal_confirmation_count == 3
            assert not env.engine_config.trailing_enabled
            self.num_timesteps = 0

        def learn(self, total_timesteps):
            self.num_timesteps = total_timesteps

        def predict(self, obs, deterministic):
            return np.array([0.5, 0, 0, 0]), None

        def save(self, path):
            Path(path + ".zip").write_text("test", encoding="utf-8")

    monkeypatch.setitem(sys.modules, "stable_baselines3", SimpleNamespace(PPO=Model))
    config = load_futures_v2_config()
    config["engine"].update(reversal_confirmation_count=3, trailing_enabled=False)
    config_path = tmp_path / "custom.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    report = run(samples(), tmp_path / "three", 32, 42, 0.2, config_path=config_path)
    metadata = json.loads((tmp_path / "three_metadata.json").read_text(encoding="utf-8"))
    assert report["reversal_confirmation_count"] == metadata["reversal_confirmation_count"] == 3
    assert report["policy_exit"] == "3_consecutive_opposite_signals_with_opposite_momentum"


def test_csv_requires_expected_headers(tmp_path):
    path = tmp_path / "invalid.csv"
    path.write_text("Timestamp,Price\n", encoding="utf-8")
    with pytest.raises(ValueError, match="headers"):
        load_csv_rows(path)


def test_cli_passes_ema_filter_to_run(monkeypatch, tmp_path):
    import sys
    import train_futures_ppo

    calls = []
    monkeypatch.setattr(train_futures_ppo, "load_sheet_rows", lambda *_args: [])
    monkeypatch.setattr(train_futures_ppo, "run", lambda *args, **kwargs: calls.append(kwargs) or {})
    monkeypatch.setattr(
        sys, "argv",
        [
            "train_futures_ppo.py", "--sheet", "--model-path", str(tmp_path / "model"),
            "--ema-trend-filter", "--ema-min-sep-atr", "0.75",
        ],
    )
    train_futures_ppo.main()
    assert calls[0]["ema_trend_filter"] is True
    assert calls[0]["ema_min_sep_atr"] == 0.75


def test_v2_training_uses_custom_config_and_allows_point_trail_activation(tmp_path):
    config = load_futures_v2_config()
    config["engine"]["tp_rr_bounds"] = [1.1, 1.1]
    config["engine"]["trail_activation_r"] = None
    config["engine"]["trail_activation_points"] = 12.0
    config_path = tmp_path / "rr-experiment.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")

    engine_config = futures_v2_engine_config(config_path)
    episodes, _ = build_episodes(samples(days=10), config_path=config_path)

    assert engine_config.tp_rr_bounds == pytest.approx((1.1, 1.1))
    assert engine_config.trail_activation_r is None
    assert len(episodes) == 10


def test_real_ppo_training_round_trip(tmp_path):
    ppo = pytest.importorskip("stable_baselines3")
    path = tmp_path / "candidate"
    report = run(samples(), path, 32, 7, 0.2)
    assert report["actual_timesteps"] >= 32
    model = ppo.PPO.load(str(path.with_suffix(".zip")))
    episodes, _ = build_episodes(samples(days=1))
    env = CrudeTradingEnv(
        [(episodes[0][1], episodes[0][2], episodes[0][3])],
        engine_config=futures_v2_engine_config(),
        warmup_ticks=100,
        observation_version="v2",
    )
    observation, _ = env.reset()
    action, _ = model.predict(observation, deterministic=True)
    assert env.action_space.contains(action)
