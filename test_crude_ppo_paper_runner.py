import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import numpy as np
import pytest

from crude_ppo_paper_runner import (
    BarAtr,
    FuturesTickRecorder,
    PaperRunner,
    RunnerLimits,
    ShadowLogWriter,
    default_model_path,
    load_policy,
    load_v2_model_config,
    load_v2_scaler,
)
from crude_tick_env import CrudeTradingEnv, TradingRewardConfig, shape_trade_reward
from crude_tick_policy import (
    EngineConfig,
    FEATURE_NAMES_V2,
    MARKET_CONTEXT_FEATURE_NAMES,
    OBSERVATION_SIZE,
    OBSERVATION_SIZE_V2,
    RollingFeatureScaler,
    TickFeatureBuilder,
    TradeEngine,
    futures_v2_engine_config,
    load_futures_v2_config,
    map_action,
)

LONG_ACT = [1.0, 0.0, 1.0, 1.0]  # long, 1.0 ATR (minimum) stop, 4R target
SHORT_ACT = [0.0, 0.0, 1.0, 1.0]
HOLD_ACT = [0.5, 0.0, 1.0, 1.0]


def make_per_tick_runner(*args, **kwargs):
    kwargs.setdefault("sampling_seconds", 0)
    return PaperRunner(*args, **kwargs)


def test_default_model_path_and_environment_override(monkeypatch, tmp_path):
    monkeypatch.delenv("PPO_MODEL_PATH", raising=False)
    assert default_model_path() == (
        Path(__file__).resolve().parent / "models" / "ppo_futures_v2"
        / "futures_exit3_ema_notrail_seed123_v1.zip"
    )

    override = tmp_path / "custom-model.zip"
    monkeypatch.setenv("PPO_MODEL_PATH", str(override))
    assert default_model_path() == override


def test_default_model_loads_its_config_scaler_and_v2_observation(monkeypatch):
    from crude_ppo_paper_runner import EMA_MIN_SEP_ATR, infer_observation_version
    from crude_tick_policy import engine_config_from_futures_v2_config

    monkeypatch.delenv("PPO_MODEL_PATH", raising=False)
    path = default_model_path()
    assert infer_observation_version(path) == "v2"
    config = load_v2_model_config(path)
    engine = engine_config_from_futures_v2_config(config)
    assert engine.reversal_confirmation_count == 3
    assert not engine.trailing_enabled
    assert EMA_MIN_SEP_ATR == 0.0
    assert load_v2_scaler(path, config) is not None
    policy = load_policy(default_model_path())
    action = policy(np.zeros(OBSERVATION_SIZE_V2 + 1, dtype=np.float32))
    assert action.shape == (4,)


def _v2_runner_config(*, warmup_samples=1, max_gap=5):
    config = load_futures_v2_config()
    config["sampling"].update(
        min_interval_seconds=1,
        max_interval_seconds=3,
        move_threshold_atr=0.1,
        max_feed_gap_seconds=max_gap,
        jump_atr_multiplier=3.5,
        jump_rearm_samples=2,
        warmup_samples=warmup_samples,
    )
    config["scaler"].update(window_size=5, min_samples=2)
    return config


def _seed_scaler(config):
    scaler = RollingFeatureScaler(**config["scaler"])
    scaler.transform_then_update(np.ones(len(MARKET_CONTEXT_FEATURE_NAMES)))
    scaler.transform_then_update(np.ones(len(MARKET_CONTEXT_FEATURE_NAMES)) * 2)
    return scaler


def test_v2_runner_observation_and_raw_tick_stop_safety_on_jump(tmp_path):
    config = _v2_runner_config()
    observations = []

    def policy(observation):
        observations.append(observation.copy())
        return np.asarray(LONG_ACT)

    runner = PaperRunner(
        policy,
        ShadowLogWriter(tmp_path),
        fixed_atr=2.0,
        engine_config=futures_v2_engine_config(),
        observation_version="v2",
        scaler=_seed_scaler(config),
        v2_config=config,
    )
    start = datetime(2026, 10, 26, 10, 0)
    assert runner.on_tick(start, 100.0, volume=10, oi=1000) == []
    entry = runner.on_tick(start + timedelta(seconds=1), 101.0, volume=15, oi=1004)

    assert entry[0]["type"] == "entry" and runner.engine.side == 1
    assert observations[-1].shape == (OBSERVATION_SIZE_V2 + 1,)
    assert runner.engine.config.trailing_enabled

    # This adverse >3.5 ATR tick is flagged for entries but still hits the live stop.
    exit_events = runner.on_tick(start + timedelta(seconds=2), 90.0, volume=18, oi=1001)
    assert len(exit_events) == 1
    assert exit_events[0]["reason"] == "stop_loss"
    assert runner.engine.side == 0
    assert runner._jump_guard_active
    assert len(observations) == 2


def test_v2_gap_resets_warmup_and_stale_poll_blocks_entries(tmp_path):
    config = _v2_runner_config(warmup_samples=2, max_gap=5)
    observations = []
    runner = PaperRunner(
        lambda observation: (observations.append(observation.copy()) or np.asarray(LONG_ACT)),
        ShadowLogWriter(tmp_path),
        fixed_atr=2.0,
        engine_config=futures_v2_engine_config(),
        observation_version="v2",
        scaler=_seed_scaler(config),
        v2_config=config,
    )
    start = datetime(2026, 10, 26, 10, 0)
    assert runner.on_tick(start, 100.0) == []
    assert runner._samples_since_reset == 1 and not observations
    runner.notify_feed_poll(runner._last_tick_monotonic + 6)
    assert runner._feed_stale_reset
    assert runner.on_tick(start + timedelta(seconds=10), 100.2) == []
    assert runner._samples_since_reset == 1 and not observations


def test_v2_ema_updates_during_warmup_match_training(tmp_path):
    config = _v2_runner_config(warmup_samples=4)
    runner = PaperRunner(
        lambda observation: np.asarray(HOLD_ACT),
        ShadowLogWriter(tmp_path), fixed_atr=10,
        engine_config=EngineConfig(confirmed_reversal_exit=True, trailing_enabled=False),
        observation_version="v2", scaler=_seed_scaler(config), v2_config=config,
    )
    prices = [100.0, 101.0, 102.0, 101.0, 100.0, 99.0]
    env = CrudeTradingEnv(
        [(prices, 10)], engine_config=EngineConfig(
            confirmed_reversal_exit=True, trailing_enabled=False,
        ), warmup_ticks=3, ema_trend_filter=True, ema_min_sep_atr=0.0,
    )
    env.reset()
    start = datetime(2026, 10, 26, 10, 0)
    runner.on_tick(start, prices[0], volume=1, oi=1000)
    assert runner._ema_90 == pytest.approx(env._ema_90)
    for i, price in enumerate(prices[1:], 1):
        env.step(np.asarray(HOLD_ACT, dtype=np.float32))
        runner.on_tick(start + timedelta(seconds=i), price, volume=1, oi=1000)
        assert runner._ema_90 == pytest.approx(env._ema_90)
        assert runner._ema_300 == pytest.approx(env._ema_300)
        for side in (-1, 1):
            expected = (
                side * (price - env._ema_90) > 0
                and side * (env._ema_90 - env._ema_300) > 0
                and side * (env._ema_90 - runner._previous_ema_90) > 0
            )
            assert runner._ema_trend_allows_entry(side, price, 10) == expected


def test_v2_trail_active_state_is_reflected_in_paper_exit_logging(tmp_path):
    runner = PaperRunner(
        lambda _observation: np.asarray(HOLD_ACT),
        ShadowLogWriter(tmp_path),
        fixed_atr=2.0,
        engine_config=futures_v2_engine_config(),
        observation_version="v2",
        scaler=_seed_scaler(_v2_runner_config()),
        v2_config=_v2_runner_config(),
    )
    entry = runner.engine.step(
        100.0, 2.0, np.asarray(LONG_ACT), momentum=(1.0, 1.0)
    )[0]
    assert entry["type"] == "entry"
    events = runner.engine.check_price(entry["take_profit"] + 0.1)

    assert events[0]["reason"] == "take_profit"
    assert events[0]["trail_active"] is True
    runner._emit(datetime(2026, 10, 26, 10, 0), events)
    row = ShadowLogWriter._sheet_row(events[0])
    assert row["Trail Active"] is True
    assert row["Gross PnL Points"] > row["Underlying PnL Points"]


def test_v2_model_and_scaler_metadata_must_match_observation_contract(monkeypatch, tmp_path):
    import numpy_ppo

    model_path = tmp_path / "models" / "ppo_futures_v2" / "candidate.zip"
    model_path.parent.mkdir(parents=True)
    model_path.write_bytes(b"fake")
    config = _v2_runner_config()
    scaler = RollingFeatureScaler(**config["scaler"])
    for value in (np.ones(7), np.ones(7) * 2):
        scaler.transform_then_update(value)
    model_path.with_name("candidate_scaler.json").write_text(
        json.dumps(scaler.state_dict()), encoding="utf-8"
    )
    metadata = {
        "schema_version": 2,
        "observation_version": "v2",
        "observation_features": list(FEATURE_NAMES_V2) + ["pending_reversal_fraction"],
        "scaler_file": "candidate_scaler.json",
    }
    model_path.with_name("candidate_metadata.json").write_text(
        json.dumps(metadata), encoding="utf-8"
    )
    fake_model = SimpleNamespace(
        observation_space=SimpleNamespace(shape=(OBSERVATION_SIZE_V2 + 1,)),
        predict=lambda observation, deterministic: (np.asarray(HOLD_ACT), None),
    )
    monkeypatch.setattr(numpy_ppo, "load_numpy_policy", lambda _path: fake_model)

    loaded_scaler = load_v2_scaler(model_path, config)
    action = load_policy(model_path, "v2")(np.zeros(OBSERVATION_SIZE_V2 + 1))
    assert len(loaded_scaler.state_dict()["values"]) == 2
    assert action.shape == (4,)

    metadata["observation_features"][0] = "wrong_feature"
    model_path.with_name("candidate_metadata.json").write_text(
        json.dumps(metadata), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="observation contract"):
        load_policy(model_path, "v2")


def test_v2_runner_loads_the_model_specific_experiment_config(tmp_path):
    model_path = tmp_path / "candidate.zip"
    config = _v2_runner_config()
    config["engine"]["tp_rr_bounds"] = [1.1, 1.1]
    config["engine"]["trail_activation_r"] = None
    config["engine"]["trail_activation_points"] = 12.0
    config_path = tmp_path / "candidate_config.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    model_path.with_name("candidate_metadata.json").write_text(
        json.dumps({"config_file": config_path.name}), encoding="utf-8"
    )

    loaded = load_v2_model_config(model_path)

    assert loaded["engine"]["tp_rr_bounds"] == [1.1, 1.1]
    assert loaded["engine"]["trail_activation_r"] is None


def test_v2_model_config_checks_confirmation_metadata_and_supports_older_metadata(tmp_path):
    model_path = tmp_path / "candidate.zip"
    config = _v2_runner_config()
    config["engine"].update(reversal_confirmation_count=3, trailing_enabled=False)
    config_path = tmp_path / "candidate_config.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    metadata_path = tmp_path / "candidate_metadata.json"
    metadata = {"config_file": config_path.name}
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    assert load_v2_model_config(model_path)["engine"]["reversal_confirmation_count"] == 3
    metadata["reversal_confirmation_count"] = 2
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    with pytest.raises(ValueError, match="confirmation count does not match"):
        load_v2_model_config(model_path)
    metadata["reversal_confirmation_count"] = 3
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    assert load_v2_model_config(model_path)["engine"]["trailing_enabled"] is False


def test_runner_observation_uses_configured_confirmation_count(tmp_path):
    observations = []
    runner = make_per_tick_runner(
        lambda obs: observations.append(obs.copy()) or np.asarray(HOLD_ACT),
        ShadowLogWriter(tmp_path), fixed_atr=10,
        engine_config=EngineConfig(confirmed_reversal_exit=True, reversal_confirmation_count=3),
    )
    start = datetime(2026, 10, 26, 10, 0)
    runner.on_tick(start, 100)
    runner.engine.reversal_streak = 2
    runner.on_tick(start + timedelta(seconds=1), 101)
    assert observations[-1][-1] == pytest.approx(2 / 3)


def test_run_once_uses_checkpoint_engine_config(monkeypatch, tmp_path):
    import crude_ppo_paper_runner as module

    model = tmp_path / "candidate.zip"
    config = _v2_runner_config()
    config["engine"].update(reversal_confirmation_count=3, trailing_enabled=False)
    (tmp_path / "candidate_config.json").write_text(json.dumps(config), encoding="utf-8")
    (tmp_path / "candidate_metadata.json").write_text(
        json.dumps({"config_file": "candidate_config.json"}), encoding="utf-8"
    )
    captured = []
    monkeypatch.setattr(module, "load_v2_scaler", lambda *args: _seed_scaler(config))
    monkeypatch.setattr(module, "load_policy", lambda *args: lambda obs: np.asarray(HOLD_ACT))
    monkeypatch.setattr(module, "csv_ticks", lambda path: iter(()))
    original_runner = module.PaperRunner
    def create_runner(*args, **kwargs):
        captured.append(kwargs["engine_config"])
        return original_runner(*args, **kwargs)
    monkeypatch.setattr(module, "PaperRunner", create_runner)
    args = SimpleNamespace(
        mode="v2", no_sheet=True, token=None, no_futures_recording=True,
        log_dir=tmp_path, local_logs=False, atr=10.0, source="csv", ticks=tmp_path / "ticks.csv",
    )
    module.run_once(args, model)
    assert captured[0].reversal_confirmation_count == 3
    assert captured[0].trailing_enabled is False


def test_background_runner_uses_checkpoint_engine_config(monkeypatch, tmp_path):
    import threading
    import crude_ppo_paper_runner as module

    model = tmp_path / "candidate.zip"
    config = _v2_runner_config()
    config["engine"].update(reversal_confirmation_count=3, trailing_enabled=False)
    (tmp_path / "candidate_config.json").write_text(json.dumps(config), encoding="utf-8")
    (tmp_path / "candidate_metadata.json").write_text(
        json.dumps({
            "schema_version": 2, "observation_version": "v2",
            "config_file": "candidate_config.json",
        }), encoding="utf-8"
    )
    captured = []
    stop = threading.Event()
    original_runner = module.PaperRunner
    def create_runner(*args, **kwargs):
        captured.append(kwargs["engine_config"])
        return original_runner(*args, **kwargs)
    def ticks(*args):
        stop.set()
        yield datetime(2026, 10, 26, 10, 0), 100.0
    monkeypatch.setenv("ENABLE_PPO_FUTURES_RECORDING", "0")
    monkeypatch.setattr(module, "PaperRunner", create_runner)
    monkeypatch.setattr(module, "PpoSheetSink", lambda: None)
    monkeypatch.setattr(module, "load_v2_scaler", lambda *args: _seed_scaler(config))
    monkeypatch.setattr(module, "load_policy", lambda *args: lambda obs: np.asarray(HOLD_ACT))
    monkeypatch.setattr(module, "resolve_front_month_token", lambda: "123")
    monkeypatch.setattr(module, "seed_atr_from_history", lambda *args: False)
    monkeypatch.setattr(module, "angel_ticks", ticks)
    module.run_live_forever(model_path=model, stop_event=stop, retry_seconds=0)
    assert captured[0].reversal_confirmation_count == 3
    assert captured[0].trailing_enabled is False


def test_runner_samples_every_ten_seconds_and_uses_ema_entry_filter(tmp_path):
    observations = []

    def policy(observation):
        observations.append(observation.copy())
        return np.asarray(LONG_ACT)

    runner = PaperRunner(
        policy,
        ShadowLogWriter(tmp_path),
        fixed_atr=2.0,
        engine_config=EngineConfig(confirmed_reversal_exit=True, trailing_enabled=False),
    )
    start = datetime(2026, 10, 26, 10, 0)

    assert runner.on_tick(start, 100.0) == []
    assert runner.on_tick(start + timedelta(seconds=9), 120.0) == []
    events = runner.on_tick(start + timedelta(seconds=10), 101.0)

    assert len(observations) == 2
    assert observations[0].shape == (OBSERVATION_SIZE + 1,)
    assert events[0]["type"] == "entry" and events[0]["side"] == "LONG"


def test_runner_exits_after_two_opposite_signals_with_opposite_momentum(tmp_path):
    policy_calls = 0

    def policy(_observation):
        nonlocal policy_calls
        policy_calls += 1
        return np.asarray(LONG_ACT if policy_calls <= 2 else SHORT_ACT)

    runner = PaperRunner(
        policy,
        ShadowLogWriter(tmp_path),
        fixed_atr=50.0,
        engine_config=EngineConfig(confirmed_reversal_exit=True, trailing_enabled=False),
    )
    start = datetime(2026, 10, 26, 10, 0)
    assert runner.on_tick(start, 100.0) == []
    entry = runner.on_tick(start + timedelta(seconds=10), 105.0)
    assert entry[0]["type"] == "entry"

    for sample in range(1, 11):
        assert runner.on_tick(
            start + timedelta(seconds=10 * (sample + 1)), 105.0 - sample
        ) == []

    exit_events = runner.on_tick(start + timedelta(seconds=120), 94.0)
    assert len(exit_events) == 1
    assert exit_events[0]["type"] == "exit"
    assert exit_events[0]["reason"] == "policy_exit"


def test_long_take_profit_with_slippage():
    engine = TradeEngine(
        EngineConfig(slippage_points=0.1, sl_atr_bounds=(1.0, 1.0))
    )
    assert engine.step(100.0, 1.0, LONG_ACT)[0]["type"] == "entry"
    assert engine.entry == pytest.approx(100.1)
    assert engine.risk == pytest.approx(1.0)
    event = engine.step(104.2, 1.0, HOLD_ACT)[0]
    assert event["reason"] == "take_profit"
    assert event["pnl_points"] == pytest.approx(104.2 - 0.1 - 100.1)


def test_short_stop_and_stop_never_loosens():
    engine = TradeEngine()
    engine.step(100.0, 1.0, SHORT_ACT)
    sl = engine.sl
    engine.step(99.9, 1.0, [0.5, 1.0, 1.0, 1.0])  # asks for a 3 ATR stop
    assert engine.sl == pytest.approx(sl)
    event = engine.step(101.1, 1.0, HOLD_ACT)[0]
    assert event["reason"] == "stop_loss" and event["pnl_r"] < 0


def test_trailing_stop_locks_profit():
    engine = TradeEngine(
        EngineConfig(
            sl_atr_bounds=(1.0, 1.0),
            tp_rr_bounds=(3.0, 3.0),
            trail_activation_points=1.5,
            trail_breakeven_buffer_points=0.5,
        )
    )
    engine.step(100.0, 1.0, [1.0, 0.0, 1.0, 0.0])  # 1.0 risk, 0.5R trail
    engine.step(101.4, 1.0, [0.5, 0.0, 1.0, 0.0])
    assert not engine.trail_active and engine.sl == pytest.approx(99.0)
    engine.step(101.5, 1.0, [0.5, 0.0, 1.0, 0.0])
    assert engine.trail_active and engine.sl == pytest.approx(101.0)
    event = engine.step(101.0, 1.0, HOLD_ACT)[0]
    assert event["reason"] == "trailing_stop" and event["pnl_r"] > 0
    assert event["trail_active"]


def test_trail_stays_inactive_below_fixed_activation_points():
    engine = TradeEngine(
        EngineConfig(sl_atr_bounds=(1.0, 1.0), tp_rr_bounds=(3.0, 3.0))
    )  # default 12 point activation
    engine.step(100.0, 1.0, [1.0, 0.0, 1.0, 0.0])
    engine.step(100.0 + 1.5, 1.0, [0.5, 0.0, 1.0, 0.0])  # past +1R, below +12 points
    assert not engine.trail_active and engine.sl == pytest.approx(99.0)


@pytest.mark.parametrize(
    ("side", "action", "prices"),
    [
        ("LONG", LONG_ACT, [100.0, 115.0, 104.0, 140.0]),
        ("SHORT", SHORT_ACT, [100.0, 85.0, 96.0, 60.0]),
    ],
)
def test_paper_mode_without_trailing_keeps_initial_stop_and_can_reach_target(
    side, action, prices
):
    engine = TradeEngine(EngineConfig(trailing_enabled=False))
    entry = engine.step(prices[0], 10.0, action)[0]
    initial_stop = entry["stop_loss"]
    assert entry["side"] == side
    assert engine.step(prices[1], 10.0, HOLD_ACT) == []
    assert engine.step(prices[2], 10.0, HOLD_ACT) == []
    assert not engine.trail_active
    assert engine.sl == pytest.approx(initial_stop)
    target_exit = engine.step(prices[3], 10.0, HOLD_ACT)[0]
    assert target_exit["reason"] == "take_profit"


def test_trail_jumps_to_breakeven_on_activation_then_ratchets_long():
    engine = TradeEngine(
        EngineConfig(
            sl_atr_bounds=(1.0, 1.0),
            tp_rr_bounds=(5.0, 5.0),
            trail_activation_points=2.0,
            trail_breakeven_buffer_points=1.0,
        )
    )
    engine.step(100.0, 1.0, [1.0, 0.0, 1.0, 1.0])  # risk 1.0, 1R trail gap
    engine.step(102.0, 1.0, [0.5, 0.0, 1.0, 1.0])
    assert engine.trail_active and engine.sl == pytest.approx(101.0)  # entry + buffer


def test_trail_ratchets_only_upward_long():
    engine = TradeEngine(
        EngineConfig(
            sl_atr_bounds=(1.0, 1.0),
            tp_rr_bounds=(5.0, 5.0),
            trail_activation_points=2.0,
            trail_breakeven_buffer_points=1.0,
        )
    )
    engine.step(100.0, 1.0, [1.0, 0.0, 1.0, 0.0])  # 0.5R gap
    levels = []
    for price in (102.0, 103.0, 102.6):
        engine.step(price, 1.0, [0.5, 0.0, 1.0, 0.0])
        levels.append(engine.sl)
    assert levels == sorted(levels) and levels[1] == pytest.approx(102.5)
    assert levels[2] == pytest.approx(102.5)


def test_trail_ratchets_only_downward_short():
    engine = TradeEngine(
        EngineConfig(
            sl_atr_bounds=(1.0, 1.0),
            tp_rr_bounds=(3.0, 3.0),
            trail_activation_points=2.0,
            trail_breakeven_buffer_points=1.0,
        )
    )
    engine.step(100.0, 1.0, [0.0, 0.0, 1.0, 0.0])
    engine.step(98.0, 1.0, [0.5, 0.0, 1.0, 0.0])
    assert engine.trail_active and engine.sl == pytest.approx(98.5)
    first = engine.sl
    engine.step(98.3, 1.0, [0.5, 0.0, 1.0, 0.0])
    assert engine.sl == pytest.approx(first)
    event = engine.step(98.6, 1.0, HOLD_ACT)[0]
    assert event["reason"] == "trailing_stop"


def test_reward_bonus_and_early_stop_penalty():
    cfg = TradingRewardConfig()
    win = {"pnl_r": 2.5, "reason": "take_profit", "hold_ticks": 50}
    loss = {"pnl_r": -1.0, "reason": "stop_loss", "hold_ticks": 3}
    assert cfg.early_stop_penalty == pytest.approx(1.0)
    assert shape_trade_reward(win, cfg) > 2.5 + cfg.target_bonus - 1e-9
    assert shape_trade_reward(loss, cfg) == pytest.approx(-1.0 - cfg.early_stop_penalty)


def test_env_trades_and_closes_at_episode_end():
    prices = np.linspace(100, 110, 40)
    env = CrudeTradingEnv([(prices, 2.0)], warmup_ticks=3)
    obs, _ = env.reset(seed=0)
    assert obs.shape == (OBSERVATION_SIZE,)
    exits, done = [], False
    while not done:
        obs, _, done, _, info = env.step(np.asarray(LONG_ACT, dtype=np.float32))
        exits += [e for e in info["events"] if e["type"] == "exit"]
    assert exits and exits[-1]["pnl_r"] > 0


def test_runner_disables_local_logs_by_default_and_respects_daily_limit(tmp_path):
    log_dir = tmp_path / "ppo_shadow_logs"
    writer = ShadowLogWriter(log_dir)
    runner = make_per_tick_runner(
        lambda obs: np.asarray(LONG_ACT),
        writer,
        limits=RunnerLimits(max_trades_per_day=1),
        fixed_atr=2.0,
    )
    start = datetime(2026, 10, 26, 10, 0, tzinfo=timezone(timedelta(hours=5, minutes=30)))
    prices = [100.0, 101.0, 99.0, 102.0, 103.0, 104.0]
    for i, price in enumerate(prices):
        runner.on_tick(start + timedelta(seconds=i), price)
    assert not log_dir.exists()
    assert writer.trades == 1 and writer.pnl_points < 0
    assert runner.engine.side == 0  # max_trades_per_day blocked re-entry


def test_runner_can_opt_in_to_local_logs(tmp_path):
    log_dir = tmp_path / "ppo_shadow_logs"
    writer = ShadowLogWriter(log_dir, local_logging=True)
    runner = make_per_tick_runner(
        lambda obs: np.asarray(LONG_ACT),
        writer,
        fixed_atr=2.0,
    )
    start = datetime(2026, 10, 26, 10, 0, tzinfo=timezone(timedelta(hours=5, minutes=30)))
    for i, price in enumerate([100.0, 101.0, 99.0, 102.0, 103.0, 104.0]):
        runner.on_tick(start + timedelta(seconds=i), price)
    files = list(log_dir.iterdir())
    assert {f.name for f in files} == {"ppo_paper_events_2026-10-26.jsonl", "ppo_paper_summary.json"}


def test_runner_records_ticks_before_atr_warmup_and_after(tmp_path):
    class Store:
        def __init__(self):
            self.rows = []

        def append(self, rows):
            self.rows.extend(rows)

    store = Store()
    atr = BarAtr(period=2)
    recorder = FuturesTickRecorder("123", store)
    runner = make_per_tick_runner(
        lambda obs: np.asarray(HOLD_ACT),
        ShadowLogWriter(tmp_path),
        atr_source=atr,
        tick_recorder=recorder,
    )
    start = datetime(2026, 10, 26, 10, 0)
    runner.on_tick(start, 100.0)
    atr.seed([(101.0, 99.0, 100.0), (102.0, 100.0, 101.0)])
    runner.on_tick(start + timedelta(seconds=1), 101.0)
    runner.on_tick(start + timedelta(seconds=10), 101.0)
    recorder.close()
    assert len(store.rows) == 2
    assert store.rows[0][2] == "" and store.rows[1][2] == pytest.approx(2.0)


def test_recording_failure_does_not_block_paper_trading(tmp_path, caplog):
    caplog.set_level("INFO", logger="crude_ppo_paper")

    class Recorder:
        def __init__(self):
            self.fail = True

        def record(self, timestamp, price, atr):
            if self.fail:
                raise OSError("disk unavailable")

    recorder = Recorder()
    runner = make_per_tick_runner(
        lambda obs: np.asarray(LONG_ACT), ShadowLogWriter(tmp_path),
        fixed_atr=2.0, tick_recorder=recorder,
    )
    start = datetime(2026, 10, 26, 10, 0)
    assert runner.on_tick(start, 100.0) == []
    assert runner.on_tick(start + timedelta(seconds=1), 101.0)[0]["side"] == "LONG"
    assert caplog.text.count("PPO futures tick recording failed") == 1
    recorder.fail = False
    runner.on_tick(start + timedelta(seconds=2), 101.0)
    assert "PPO futures tick recording recovered" in caplog.text


@pytest.mark.parametrize("enabled", [True, False])
def test_background_runner_wires_optional_futures_recording(monkeypatch, tmp_path, enabled):
    import threading
    import crude_ppo_paper_runner as module

    stop = threading.Event()
    recorders = []
    rows = []
    policy_paths = []
    runner_configs = []
    def recorder_factory(token, **kwargs):
        class Store:
            def append(self, batch):
                rows.extend(batch)
        recorder = FuturesTickRecorder(token, Store(), **kwargs)
        recorders.append(recorder)
        return recorder

    def ticks(*args):
        yield datetime(2026, 10, 26, 10, 0), 8050.0
        yield datetime(2026, 10, 26, 10, 0, 30), 8050.0
        stop.set()

    real_runner = module.PaperRunner

    def runner_factory(*args, **kwargs):
        runner_configs.append(kwargs)
        return real_runner(*args, **kwargs)

    def policy_loader(path):
        policy_paths.append(path)
        return lambda obs: np.asarray(HOLD_ACT)

    monkeypatch.setenv("ENABLE_PPO_FUTURES_RECORDING", "1" if enabled else "0")
    monkeypatch.delenv("PPO_MODEL_PATH", raising=False)
    monkeypatch.setattr(module, "FuturesTickRecorder", recorder_factory)
    monkeypatch.setattr(module, "PaperRunner", runner_factory)
    monkeypatch.setattr(module, "PpoSheetSink", lambda: None)
    monkeypatch.setattr(module, "resolve_front_month_token", lambda: "123")
    monkeypatch.setattr(module, "seed_atr_from_history", lambda *args: False)
    monkeypatch.setattr(module, "load_policy", policy_loader)
    monkeypatch.setattr(module, "angel_ticks", ticks)

    module.run_live_forever(stop_event=stop, retry_seconds=0)

    assert bool(recorders) is enabled
    assert bool(rows) is enabled
    assert policy_paths == [default_model_path()]
    assert runner_configs[0]["sampling_seconds"] == 10
    assert runner_configs[0]["engine_config"].confirmed_reversal_exit
    assert runner_configs[0]["engine_config"].reversal_confirmation_count == 3
    assert not runner_configs[0]["engine_config"].trailing_enabled
    assert runner_configs[0]["observation_version"] == "v2"
    assert runner_configs[0]["scaler"] is not None
    if enabled:
        assert recorders[0].schema_version == 2
    assert "option_quote_source" not in runner_configs[0]


def test_ppo_sheet_keeps_futures_trade_data_and_legacy_option_columns_blank(monkeypatch):
    import sheets_logger

    class Worksheet:
        def __init__(self):
            self.headers = sheets_logger.PPO_SHEET_COLUMNS[:15]
            self.col_count = 15
            self.added_columns = 0
            self.rows = []

        def row_values(self, row):
            return self.headers

        def add_cols(self, count):
            self.added_columns += count
            self.col_count += count

        def update(self, cell, rows):
            assert cell == "A1"
            self.headers = rows[0]

        def append_row(self, row):
            self.rows.append(row)

    worksheet = Worksheet()

    class Book:
        def worksheet(self, title):
            return worksheet

    class Client:
        def open(self, name):
            return Book()

    monkeypatch.setattr(sheets_logger, "get_gspread_client", Client)

    futures_row = ShadowLogWriter._sheet_row(
        {
            "timestamp": "2026-10-26T10:01:00+05:30",
            "entry_timestamp": "2026-10-26T10:00:00+05:30",
            "side": "LONG",
            "entry_price": 100.0,
            "exit_price": 101.0,
            "signal_price": 101.0,
            "reason": "take_profit",
            "gross_pnl_inr": 100.0,
            "charges_inr": 50.0,
            "net_pnl_inr": 50.0,
            "pnl_points": 1.0,
            "pnl_r": 1.0,
            "stop_loss": 99.0,
            "take_profit": 101.0,
            "trail_active": False,
            "hold_ticks": 10,
        }
    )
    assert sheets_logger.log_ppo_trade(futures_row)
    assert worksheet.added_columns == len(sheets_logger.PPO_SHEET_COLUMNS) - 15
    assert "Option Side" in worksheet.headers and "Underlying PnL R" in worksheet.headers
    assert worksheet.rows[0][worksheet.headers.index("Symbol")] == "CRUDEOIL"
    assert worksheet.rows[0][worksheet.headers.index("Action")] == "LONG"
    assert worksheet.rows[0][worksheet.headers.index("Option Side")] == ""
    assert worksheet.rows[0][worksheet.headers.index("Underlying PnL Points")] == 1.0


def test_paper_runner_records_futures_price_pnl(tmp_path):
    writer = ShadowLogWriter(tmp_path)
    hold_one_rr = [0.5, 0.0, 0.0, 1.0]
    actions = iter([HOLD_ACT] * 20 + [[1.0, 0.0, 0.0, 1.0], hold_one_rr, hold_one_rr])
    runner = make_per_tick_runner(
        lambda obs: np.asarray(next(actions)), writer, fixed_atr=2.0
    )
    start = datetime(2026, 10, 26, 10, 0)
    entry_events = []
    prices = [100.0] * 15 + [100.5] * 5 + [101.0]
    for index, price in enumerate(prices):
        events = runner.on_tick(start + timedelta(seconds=index), price)
        if events:
            entry_events = events
    assert entry_events[0]["type"] == "entry"
    assert entry_events[0]["side"] == "LONG"
    assert entry_events[0]["entry_price"] == pytest.approx(101.0)

    runner.on_tick(start + timedelta(seconds=21), 102.0)
    exit_events = runner.on_tick(start + timedelta(seconds=22), 103.0)

    assert exit_events[0]["type"] == "exit"
    assert exit_events[0]["side"] == "LONG"
    assert exit_events[0]["entry_price"] == pytest.approx(101.0)
    assert exit_events[0]["exit_price"] == pytest.approx(103.0)
    assert exit_events[0]["pnl_points"] == pytest.approx(2.0)
    assert exit_events[0]["gross_pnl_inr"] == pytest.approx(200.0)
    assert exit_events[0]["net_pnl_inr"] == pytest.approx(150.0)
    row = ShadowLogWriter._sheet_row(exit_events[0])
    assert row["Symbol"] == "CRUDEOIL"
    assert row["Action"] == "LONG"
    assert row["Exit Reason"] == "take_profit"
    assert row["Exit Price"] == pytest.approx(103.0)
    assert row["Underlying Exit Price"] == pytest.approx(103.0)


def test_futures_position_flattens_at_session_end_and_realizes_pnl(tmp_path):
    actions = iter([HOLD_ACT] * 20 + [LONG_ACT])
    writer = ShadowLogWriter(tmp_path, local_logging=True)
    runner = make_per_tick_runner(
        lambda obs: np.asarray(next(actions)), writer, fixed_atr=2.0
    )
    start = datetime(2026, 10, 26, 10, 0)
    for index, price in enumerate([100.0] * 15 + [100.5] * 5 + [101.0]):
        events = runner.on_tick(start + timedelta(seconds=index), price)
    assert events[0]["type"] == "entry"

    exit_events = runner.on_tick(datetime(2026, 10, 26, 23, 25), 102.0)

    assert runner.engine.side == 0
    assert writer.trades == 1
    assert exit_events[0]["reason"] == "session_end"
    assert exit_events[0]["pnl_points"] == pytest.approx(1.0)
    assert exit_events[0]["gross_pnl_inr"] == pytest.approx(100.0)
    assert exit_events[0]["net_pnl_inr"] == pytest.approx(50.0)


def test_runner_processes_ticks_without_per_tick_output(tmp_path, capsys):
    runner = make_per_tick_runner(lambda obs: np.asarray(LONG_ACT), ShadowLogWriter(tmp_path), fixed_atr=2.0)
    start = datetime(2026, 10, 26, 10, 0, tzinfo=timezone(timedelta(hours=5, minutes=30)))
    assert runner.on_tick(start, 100.0) == []
    events = runner.on_tick(start + timedelta(seconds=1), 101.0)
    assert events[0]["type"] == "entry"
    assert capsys.readouterr().out == ""


def test_runner_processes_short_and_flat_intents_without_output(tmp_path, capsys):
    actions = iter([SHORT_ACT, SHORT_ACT, HOLD_ACT])
    runner = make_per_tick_runner(lambda obs: np.asarray(next(actions)), ShadowLogWriter(tmp_path), fixed_atr=2.0)
    start = datetime(2026, 10, 26, 10, 0)
    assert runner.on_tick(start, 100.0) == []
    events = runner.on_tick(start + timedelta(seconds=1), 99.0)
    assert events[0]["side"] == "SHORT"
    assert runner.on_tick(start + timedelta(seconds=2), 99.0) == []
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize(
    ("side", "action", "direction"),
    [("LONG", LONG_ACT, 1), ("SHORT", SHORT_ACT, -1)],
)
def test_runner_enters_both_sides_at_relaxed_momentum_thresholds(
    tmp_path, capsys, side, action, direction
):
    actions = iter([HOLD_ACT] * 20 + [action])
    runner = make_per_tick_runner(
        lambda obs: np.asarray(next(actions)), ShadowLogWriter(tmp_path), fixed_atr=20.0
    )
    start = datetime(2026, 10, 26, 10, 0)
    prices = [100.0] * 15 + [100.0 + direction] * 5 + [100.0 + 2 * direction]
    for i, price in enumerate(prices[:-1]):
        assert runner.on_tick(start + timedelta(seconds=i), price) == []

    events = runner.on_tick(start + timedelta(seconds=20), prices[-1])

    assert len(events) == 1
    assert events[0]["type"] == "entry" and events[0]["side"] == side
    assert capsys.readouterr().out == ""


def test_runner_silently_respects_daily_trade_limit(tmp_path, capsys):
    runner = make_per_tick_runner(
        lambda obs: np.asarray(LONG_ACT),
        ShadowLogWriter(tmp_path),
        limits=RunnerLimits(max_trades_per_day=0),
        fixed_atr=2.0,
    )
    start = datetime(2026, 10, 26, 10, 0, tzinfo=timezone(timedelta(hours=5, minutes=30)))
    assert runner.on_tick(start, 100.0) == []
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize(
    ("timestamp", "price", "fixed_atr"),
    [
        (datetime(2026, 10, 26, 10, 0), 0.0, 2.0),
        (datetime(2026, 10, 24, 10, 0), 100.0, 2.0),
        (datetime(2026, 10, 26, 10, 0), 100.0, None),
        (datetime(2026, 10, 26, 23, 26), 100.0, 2.0),
    ],
)
def test_runner_silently_skips_policy_when_not_evaluated(
    tmp_path, capsys, timestamp, price, fixed_atr
):
    def policy(obs):
        pytest.fail("policy must not run")

    runner = make_per_tick_runner(policy, ShadowLogWriter(tmp_path), fixed_atr=fixed_atr, atr_source=BarAtr())
    assert runner.on_tick(timestamp, price) == []
    assert capsys.readouterr().out == ""


def test_runner_flattens_before_close_and_ignores_closed_market(tmp_path):
    runner = make_per_tick_runner(lambda obs: np.asarray(LONG_ACT), ShadowLogWriter(tmp_path), fixed_atr=2.0)
    ist = timezone(timedelta(hours=5, minutes=30))
    runner.on_tick(datetime(2026, 10, 26, 22, 59, tzinfo=ist), 100.0)
    runner.on_tick(datetime(2026, 10, 26, 23, 0, tzinfo=ist), 101.0)
    assert runner.engine.side == 1
    events = runner.on_tick(datetime(2026, 10, 26, 23, 26, tzinfo=ist), 100.2)
    assert events[0]["reason"] == "session_end"
    assert runner.on_tick(datetime(2026, 10, 24, 12, 0, tzinfo=ist), 100.0) == []  # Saturday


def test_bar_atr_needs_full_period():
    atr = BarAtr(bar_seconds=60, period=2)
    base = datetime(2026, 10, 26, 10, 0, tzinfo=timezone.utc)
    for minute in range(4):
        atr.update(base + timedelta(minutes=minute), 100.0 + minute)
        atr.update(base + timedelta(minutes=minute, seconds=30), 102.0 + minute)
    assert atr.value is not None and atr.value > 0


def test_bar_atr_uses_completed_bar_close_when_calculating_gap():
    atr = BarAtr(bar_seconds=60, period=2)
    base = datetime(2026, 10, 26, 10, 0, tzinfo=timezone.utc)
    atr.update(base, 100.0)
    atr.update(base + timedelta(seconds=30), 102.0)
    atr.update(base + timedelta(minutes=1), 110.0)
    atr.update(base + timedelta(minutes=1, seconds=30), 111.0)
    atr.update(base + timedelta(minutes=2), 112.0)

    assert atr.value == pytest.approx((2.0 + 9.0) / 2.0)


def test_bar_atr_seeds_from_historical_one_minute_candles():
    from types import SimpleNamespace
    from crude_ppo_paper_runner import historical_atr_bars

    now = datetime(2026, 10, 26, 12, 7, tzinfo=timezone.utc).astimezone(ZoneInfo("Asia/Kolkata"))
    start = now.replace(minute=0, second=0, microsecond=0) - timedelta(hours=2)
    rows = [[(start + timedelta(minutes=m)).isoformat(), 100, 101 + (m % 5), 99, 100.5, 1] for m in range(120)]
    client = SimpleNamespace(get_candle_data=lambda *a, **k: {"data": rows})

    bars = historical_atr_bars(client, "T", "MCX", 300, 15, now=now)
    atr = BarAtr(300)
    atr.seed(bars)

    assert len(bars) == 15 and atr.value is not None and atr.value > 0


@pytest.mark.parametrize("failures", [1, 2, 3])
def test_seed_atr_retries_rate_limit_with_bounded_backoff(monkeypatch, failures):
    from types import SimpleNamespace
    import angel_one.smart_stream as stream
    import crude_ppo_paper_runner as module

    calls = []
    waits = []

    def history(*args):
        calls.append(args)
        if len(calls) <= failures:
            raise RuntimeError("Access denied because of exceeding access rate")
        return [(102.0, 100.0, 101.0)] * 2

    monkeypatch.setattr(stream, "get_shared_tick_store", lambda: SimpleNamespace(_client=object()))
    monkeypatch.setattr(module, "historical_atr_bars", history)
    monkeypatch.setattr(module.time, "sleep", waits.append)
    atr = BarAtr(period=2)

    assert module.seed_atr_from_history(atr, "T", "MCX") is (failures < 3)
    assert len(calls) == min(failures + 1, 3)
    assert waits == [3, 6][:min(failures, 2)]
    assert (atr.value is not None) is (failures < 3)


def test_seed_atr_does_not_retry_other_errors(monkeypatch):
    from types import SimpleNamespace
    import angel_one.smart_stream as stream
    import crude_ppo_paper_runner as module

    calls = []
    waits = []

    def history(*args):
        calls.append(args)
        raise RuntimeError("invalid credentials")

    monkeypatch.setattr(stream, "get_shared_tick_store", lambda: SimpleNamespace(_client=object()))
    monkeypatch.setattr(module, "historical_atr_bars", history)
    monkeypatch.setattr(module.time, "sleep", waits.append)

    assert not module.seed_atr_from_history(BarAtr(), "T", "MCX")
    assert len(calls) == 1
    assert waits == []


def test_heartbeat_shows_warmup_raw_intent_and_position_pnl(monkeypatch, tmp_path, caplog):
    import logging
    import crude_ppo_paper_runner as module

    clock = [100.0]
    monkeypatch.setattr(module.time, "monotonic", lambda: clock[0])
    atr = BarAtr(period=2)
    runner = make_per_tick_runner(
        lambda obs: np.asarray(LONG_ACT), ShadowLogWriter(tmp_path), atr_source=atr
    )
    start = datetime(2026, 10, 26, 10, 0)
    with caplog.at_level(logging.INFO, logger="crude_option_buyer.ppo_paper"):
        runner.log_heartbeat()
        assert "price=unavailable ATR=waiting:0/2 position=FLAT" in caplog.text
        assert "intent=none" in caplog.text

        atr.seed([(102.0, 100.0, 101.0)])
        runner.on_tick(start, 100.0)
        runner.log_heartbeat()
        assert "price=100.00 age=0s ATR=waiting:1/2" in caplog.text

        atr.seed([(100.0, 100.0, 100.0)] * 2)
        runner.log_heartbeat()
        assert "ATR=waiting:2/2" in caplog.text

        atr.seed([(102.0, 100.0, 101.0)] * 2)
        runner.on_tick(start + timedelta(seconds=1), 100.0)
        runner.log_heartbeat()
        assert "ATR=ready:2/2 position=FLAT" in caplog.text
        assert "intent=LONG" in caplog.text  # Raw intent was blocked by the EMA filter.

        runner.engine.step(100.0, 2.0, LONG_ACT)
        runner.on_tick(start + timedelta(seconds=2), 101.0)
        clock[0] = 105.0
        runner.log_heartbeat()
        assert "age=5s ATR=ready:2/2 position=LONG unrealized_gross_INR=+100.00" in caplog.text


def test_heartbeat_reports_short_position_pnl(tmp_path, caplog):
    import logging

    runner = make_per_tick_runner(
        lambda obs: np.asarray(HOLD_ACT), ShadowLogWriter(tmp_path), fixed_atr=2.0
    )
    runner.engine.step(100.0, 2.0, SHORT_ACT)
    runner.on_tick(datetime(2026, 10, 26, 10, 0), 99.0)
    with caplog.at_level(logging.INFO, logger="crude_option_buyer.ppo_paper"):
        runner.log_heartbeat()
    assert "position=SHORT unrealized_gross_INR=+100.00" in caplog.text


def test_angel_ticks_polls_heartbeat_without_new_ticks(monkeypatch):
    from types import SimpleNamespace
    import angel_one.smart_stream as stream
    import crude_ppo_paper_runner as module

    polls = []
    records = iter([None, None, {"received_at": 1, "ltp": 100.0}])
    store = SimpleNamespace(ensure_subscribed=lambda *args: None, get=lambda *a, **k: next(records))
    monkeypatch.setattr(stream, "get_shared_tick_store", lambda: store)
    monkeypatch.setattr(module.time, "sleep", lambda _: None)

    ticks = module.angel_ticks("T", "MCX", 0.25, lambda: polls.append(True))
    assert next(ticks)[1] == 100.0
    assert len(polls) == 3


def test_live_heartbeat_interval_and_startup_delay(monkeypatch, caplog):
    import logging
    import threading
    import crude_ppo_paper_runner as module

    clock = [0.0]
    waits = []
    stop = threading.Event()
    monkeypatch.setattr(stop, "wait", lambda seconds: waits.append(seconds) or stop.is_set())
    monkeypatch.setattr(module.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(module, "PpoSheetSink", lambda: None)
    monkeypatch.setattr(module, "resolve_front_month_token", lambda: "T")
    monkeypatch.setattr(module, "seed_atr_from_history", lambda *args: False)
    monkeypatch.setattr(module, "load_policy", lambda path: lambda obs: np.asarray(HOLD_ACT))
    monkeypatch.setenv("ENABLE_PPO_FUTURES_RECORDING", "0")

    def ticks(token, exchange, poll_seconds, on_poll):
        clock[0] = 59.0
        on_poll()
        assert "PPO heartbeat" not in caplog.text
        clock[0] = 60.0
        on_poll()
        yield datetime(2026, 10, 26, 10, 0), 100.0
        clock[0] = 120.0
        on_poll()
        stop.set()

    monkeypatch.setattr(module, "angel_ticks", ticks)
    with caplog.at_level(logging.INFO, logger="crude_option_buyer.ppo_paper"):
        module.run_live_forever(stop_event=stop)
    assert waits[0] == 2.0
    assert caplog.text.count("PPO heartbeat") == 2
    assert "price=unavailable" in caplog.text
    assert "price=100.00 age=60s" in caplog.text


def test_bar_atr_seed_replaces_previous_history():
    atr = BarAtr(bar_seconds=60, period=2)
    atr.seed([(110.0, 100.0, 105.0), (115.0, 105.0, 110.0)])
    seeded_value = atr.value

    atr.seed([(101.0, 99.0, 100.0), (102.0, 100.0, 101.0)])

    assert seeded_value == pytest.approx(10.0)
    assert atr.value == pytest.approx(2.0)


def test_sheet1_rows_become_episodes(monkeypatch):
    import json, sys, types
    from crude_tick_env import CrudeTradingEnv, load_sheet1_trades

    header = ["Entry Timestamp", "Exit Timestamp", "Symbol", "Action", "Entry Price",
              "Exit Price", "Entry ATR", "PnL", "Intratrade Option Prices"]
    path = json.dumps([100, 101, 102, 101.5, 103, 104, 103.5, 105])
    rows = [header,
            ["2026-10-02 10:00:00", "2026-10-02 10:05:00", "CRUDEOIL15OCT268900CE", "CE", "100", "105", "2", "500", path],
            ["2026-10-01 10:00:00", "2026-10-01 10:05:00", "CRUDEOIL15OCT268900PE", "PE", "100", "105", "2", "500", path],
            ["", "", "NIFTY", "", "", "", "", "", ""]]
    sheet = types.SimpleNamespace(get_all_values=lambda: rows)
    client = types.SimpleNamespace(open=lambda name: types.SimpleNamespace(sheet1=sheet))
    module = types.ModuleType("sheets_logger")
    module.get_gspread_client = lambda: client
    monkeypatch.setitem(sys.modules, "sheets_logger", module)

    frame = load_sheet1_trades()
    assert len(frame) == 2
    env = CrudeTradingEnv.from_tick_trades(frame)
    assert len(env.episodes) == 2 and env.episodes[0][1] == 2.0


def test_min_target_rr_and_breakeven_jump_on_trail_activation():
    from crude_tick_policy import map_action
    assert map_action([1.0, 0.5, 0.0, 0.5])[2] == pytest.approx(1.0)
    engine = TradeEngine(
        EngineConfig(
            sl_atr_bounds=(1.0, 1.0),
            tp_rr_bounds=(3.0, 3.0),
            trail_activation_points=1.0,
            trail_breakeven_buffer_points=0.25,
        )
    )
    engine.step(100.0, 1.0, [1.0, 0.0, 1.0, 1.0])  # risk 1.0, loosest 1R trail gap
    engine.step(101.0, 1.0, [0.5, 0.0, 1.0, 1.0])  # +1 point arms the trail
    assert engine.trail_active and engine.sl == pytest.approx(100.25)


def test_default_min_stop_and_custom_ranges_are_configurable():
    from crude_tick_policy import map_action
    assert map_action([0.5, 0.0, 0.0, 0.0])[1] == pytest.approx(0.8)
    assert map_action([0.5, 0.0, 0.0, 0.0], sl_atr_bounds=(1.5, 2.0))[1] == pytest.approx(1.5)
    engine = TradeEngine(EngineConfig(sl_atr_bounds=(2.0, 3.0), min_entry_momentum_atr=()))
    engine.step(100.0, 1.0, LONG_ACT, momentum=(-5.0, -5.0, -5.0))
    assert engine.risk == pytest.approx(2.0)
    with pytest.raises(ValueError):
        EngineConfig(sl_atr_bounds=(3.0, 1.0))


def test_reward_bonuses_keep_net_r_primary():
    cfg = TradingRewardConfig()
    three = shape_trade_reward({"pnl_r": 3.0, "reason": "take_profit", "hold_ticks": 50}, cfg)
    assert three - 3.0 <= 1.5


def test_three_r_bonus_and_dead_chase_penalty():
    cfg = TradingRewardConfig()
    two = shape_trade_reward({"pnl_r": 2.0, "reason": "take_profit", "hold_ticks": 50}, cfg)
    three = shape_trade_reward({"pnl_r": 3.0, "reason": "take_profit", "hold_ticks": 50}, cfg)
    assert three - two > 1.0 + cfg.target_3r_bonus - 1e-9
    prices = np.concatenate([np.linspace(100.0, 101.0, 10), np.full(50, 101.0)])
    env = CrudeTradingEnv([(prices, 2.0)], warmup_ticks=3)
    env.reset(seed=0)
    wide = np.asarray([1.0, 1.0, 1.0, 1.0], dtype=np.float32)
    rewards = [env.step(wide)[1] for _ in range(45)]
    assert env._engine.side == 1
    assert rewards[-1] == pytest.approx(-cfg.dead_chase_penalty)


def test_entry_requires_short_and_medium_term_momentum_only():
    engine = TradeEngine()
    assert engine.step(100.0, 1.0, LONG_ACT, momentum=(0.5, 0.09, 0.5)) == []
    entry = engine.step(100.0, 1.0, LONG_ACT, momentum=(0.5, 0.5, -5.0))
    assert entry[0]["side"] == "LONG"
    engine.reset()
    assert engine.step(100.0, 1.0, SHORT_ACT, momentum=(0.5, 0.5, 0.5)) == []
    assert engine.step(100.0, 1.0, SHORT_ACT, momentum=(-0.5, -0.5, -0.5))[0]["side"] == "SHORT"


@pytest.mark.parametrize(
    ("action", "sign", "side"),
    [(LONG_ACT, 1, "LONG"), (SHORT_ACT, -1, "SHORT")],
)
def test_momentum_gate_requires_both_signed_thresholds(action, sign, side):
    engine = TradeEngine()
    assert engine.step(100.0, 1.0, action, momentum=(sign * 0.049, sign * 0.1, 0)) == []
    assert engine.step(100.0, 1.0, action, momentum=(sign * 0.05, sign * 0.099, 0)) == []
    assert engine.step(100.0, 1.0, action, momentum=(-sign * 0.2, -sign * 0.2, 0)) == []
    assert engine.step(100.0, 1.0, action, momentum=(sign * 0.05, sign * 0.1, 0))[0]["side"] == side


@pytest.mark.parametrize("direction", [0.0, 0.1, 0.25, 0.4, 0.5, 0.6, 0.75, 0.9, 1.0])
def test_action_direction_is_symmetric_around_hold(direction):
    action = [direction, 0.5, 0.5, 0.5]
    mirror = [1.0 - direction, 0.5, 0.5, 0.5]
    mapped = map_action(action)
    mirrored = map_action(mirror)
    assert mapped[0] == -mirrored[0]
    assert mapped[1:] == pytest.approx(mirrored[1:])


def test_tick_observation_directional_features_are_mirrored():
    observations = []
    for sign in (1, -1):
        features = TickFeatureBuilder()
        for offset in (0, 1, 3, 2, 4, 5):
            features.update(100.0 + sign * offset)
        observations.append(features.observation(10.0, TradeEngine()))

    up, down = observations
    assert up[:3] == pytest.approx(-down[:3])
    assert up[3:5] == pytest.approx(down[3:5])
    assert up[5] == pytest.approx(-down[6])
    assert up[6] == pytest.approx(-down[5])
    assert up[7:9] == pytest.approx(-down[7:9])
    assert up[9] == pytest.approx(10.0 / 105.0)
    assert down[9] == pytest.approx(10.0 / 95.0)
    assert up[10:] == pytest.approx(down[10:])


def test_mirrored_trading_episodes_have_equal_rewards():
    rewards_and_exits = []
    for sign, action in [(1, LONG_ACT), (-1, SHORT_ACT)]:
        prices = 100.0 + sign * np.arange(12, dtype=float)
        env = CrudeTradingEnv(
            [(prices, 5.0)],
            engine_config=EngineConfig(slippage_points=0.1, cost_points=0.2),
            warmup_ticks=3,
        )
        env.reset(seed=0)
        rewards, exits = [], []
        done = False
        while not done:
            _, reward, done, _, info = env.step(np.asarray(action, dtype=np.float32))
            rewards.append(reward)
            exits.extend(event for event in info["events"] if event["type"] == "exit")
        rewards_and_exits.append((rewards, exits))

    long_result, short_result = rewards_and_exits
    assert long_result[1] and short_result[1]
    assert long_result[1][0]["side"] == "LONG"
    assert short_result[1][0]["side"] == "SHORT"
    assert long_result[0] == pytest.approx(short_result[0])
    assert long_result[1][0]["pnl_r"] == pytest.approx(short_result[1][0]["pnl_r"])


def test_exit_rows_go_to_ppo_sheet_with_fixed_charges(tmp_path):
    from crude_ppo_paper_runner import PpoSheetSink

    rows = []
    sink = PpoSheetSink(rows.append)
    runner = make_per_tick_runner(
        lambda obs: np.array(LONG_ACT), ShadowLogWriter(tmp_path, sheet_sink=sink), fixed_atr=1.0
    )
    start = datetime(2026, 1, 5, 10, 0, tzinfo=timezone.utc)
    runner._emit(start, runner.engine.step(100.0, 1.0, LONG_ACT))
    runner._emit(start, runner.engine.force_close(101.0, "manual"))
    sink.close()
    assert len(rows) == 1
    row = rows[0]
    assert row["Gross PnL"] == pytest.approx(100.0)
    assert row["Charges"] == 50.0 and row["Net PnL"] == pytest.approx(50.0)
    assert row["Exit Reason"] == "manual"
