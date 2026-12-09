import json
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from crude_entry_shadow_collector import (
    CrudeEntryShadowCollector,
    PpoTrainingSheetSink,
)


IST = ZoneInfo("Asia/Kolkata")


def test_shadow_collector_saves_candidate_decision_and_side_adjusted_future_labels(tmp_path):
    output = tmp_path / "entry_opportunities.jsonl"
    collector = CrudeEntryShadowCollector(output)
    signal = {
        "timestamp": datetime(2026, 10, 19, 10, 0, tzinfo=IST),
        "scenario": "Short Buildup",
        "side": "PE",
        "strike": 7200,
        "futures_price": 7000.0,
        "oi": 1200.0,
        "oi_change": 100.0,
        "volume": 500.0,
        "atr": 8.0,
        "nymex_trend": "RED",
        "market_regime": "TRENDING",
        "candle_open": 7001.0,
        "candle_high": 7003.0,
        "candle_low": 6998.0,
        "candle_close": 7000.0,
    }

    signal_id = collector.record_signal(signal)
    collector.record_decision(
        signal_id, decision="SKIPPED", reason="outcome filter veto"
    )
    collector.record_futures_tick(
        datetime(2026, 10, 19, 10, 1, tzinfo=IST), 6999.0
    )
    collector.record_futures_tick(
        datetime(2026, 10, 19, 10, 3, tzinfo=IST), 6997.0
    )
    collector.record_futures_tick(
        datetime(2026, 10, 19, 10, 5, tzinfo=IST), 6996.0
    )

    records = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    assert [record["event"] for record in records] == [
        "candidate",
        "decision",
        "futures_outcome",
    ]
    assert all(record["signal_id"] == signal_id for record in records)
    assert records[1]["decision"] == "SKIPPED"
    outcome = records[2]
    assert outcome["directional_return_points_1m"] == 1.0
    assert outcome["directional_return_points_3m"] == 3.0
    assert outcome["directional_return_points_5m"] == 4.0
    assert outcome["max_favorable_excursion_points"] == 4.0
    assert outcome["max_adverse_excursion_points"] == 0.0
    assert outcome["path_timestamps_available"] is True


def test_executed_trade_outcome_is_joinable_with_candidate_signal(tmp_path):
    output = tmp_path / "entry_opportunities.jsonl"
    collector = CrudeEntryShadowCollector(output)
    signal_id = collector.record_signal(
        {
            "timestamp": datetime(2026, 10, 19, 10, 0, tzinfo=IST),
            "side": "CE",
            "futures_price": 7000,
        }
    )
    collector.record_decision(
        signal_id,
        decision="TAKEN",
        reason="strategy signal entered",
        option_symbol="CRUDEOIL7200CE",
        option_entry_price=100.0,
    )
    collector.record_trade_outcome(
        signal_id=signal_id,
        option_symbol="CRUDEOIL7200CE",
        option_entry_price=100.0,
        option_exit_price=112.0,
        pnl_amount=1200.0,
        quantity=100,
        exit_reason="TARGET HIT",
        option_price_path=[100.0, 104.0, 112.0],
    )

    records = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    outcome = records[-1]
    assert outcome["event"] == "executed_trade_outcome"
    assert outcome["signal_id"] == signal_id
    assert outcome["pnl_points"] == 12.0
    assert outcome["pnl_amount"] == 1200.0
    assert outcome["quantity"] == 100
    assert outcome["option_price_path"] == [100.0, 104.0, 112.0]


def test_paired_option_samples_are_fresh_interval_limited_and_sheet_ready(tmp_path):
    rows = []
    sink = PpoTrainingSheetSink(rows.append)
    collector = CrudeEntryShadowCollector(
        tmp_path / "entry_opportunities.jsonl", sheet_sink=sink
    )
    start = datetime(2026, 10, 19, 10, 0, tzinfo=IST)
    signal = {
        "timestamp": start,
        "side": "CE",
        "strike": 7000,
        "futures_price": 7012.0,
        "atr": 18.0,
        "scenario": "Long Buildup",
        "nymex_trend": "GREEN",
        "candle_open": 7010.0,
        "candle_high": 7015.0,
        "candle_low": 7008.0,
        "candle_close": 7012.0,
    }
    assert collector.register_option_pair(
        "signal-1",
        signal,
        {"token": "ce-token", "symbol": "CRUDEOIL7000CE", "expiry": "19NOV2026"},
        {"token": "pe-token", "symbol": "CRUDEOIL7000PE", "expiry": "19NOV2026"},
    )

    assert collector.record_option_tick(start, "ce-token", 120.0) == 0
    assert collector.record_option_tick(start, "pe-token", 90.0) == 1
    assert collector.record_option_tick(start + timedelta(seconds=10), "ce-token", 121.0) == 0
    assert collector.record_option_tick(start + timedelta(seconds=15), "pe-token", 92.0) == 1
    assert collector.record_option_tick(start + timedelta(seconds=36), "ce-token", 123.0) == 0
    assert collector.record_option_tick(start + timedelta(seconds=40), "pe-token", 95.0) == 1

    sink.close()
    assert len(rows) == 3
    assert rows[-1]["Signal ID"] == "signal-1"
    assert rows[-1]["Seconds From Signal"] == 40
    assert rows[-1]["CE Symbol"] == "CRUDEOIL7000CE"
    assert rows[-1]["CE LTP"] == 123.0
    assert rows[-1]["PE LTP"] == 95.0

    saved = [
        json.loads(line)
        for line in (tmp_path / "entry_opportunities.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    assert sum(record["event"] == "paired_option_sample" for record in saved) == 3


def test_paired_option_samples_are_local_without_a_sheet_sink(tmp_path):
    output = tmp_path / "entry_opportunities.jsonl"
    collector = CrudeEntryShadowCollector(output)
    start = datetime(2026, 10, 19, 10, 0, tzinfo=IST)
    assert collector.sheet_sink is None
    assert collector.register_option_pair(
        "signal-1",
        {"timestamp": start},
        {"token": "ce-token", "symbol": "CRUDEOIL7000CE", "expiry": "19NOV2026"},
        {"token": "pe-token", "symbol": "CRUDEOIL7000PE", "expiry": "19NOV2026"},
    )

    assert collector.record_option_tick(start, "ce-token", 120.0) == 0
    assert collector.record_option_tick(start, "pe-token", 90.0) == 1

    records = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    assert len(records) == 1
    assert records[0]["event"] == "paired_option_sample"
    assert records[0]["CE LTP"] == 120.0
    assert records[0]["PE LTP"] == 90.0


def test_paired_option_capture_rejects_different_expiries(tmp_path):
    collector = CrudeEntryShadowCollector(tmp_path / "entry_opportunities.jsonl")
    assert not collector.register_option_pair(
        "signal-1",
        {"timestamp": datetime(2026, 10, 19, 10, 0, tzinfo=IST)},
        {"token": "ce-token", "expiry": "19NOV2026"},
        {"token": "pe-token", "expiry": "26NOV2026"},
    )


def test_paired_option_subscriptions_expire_after_capture_window(tmp_path):
    collector = CrudeEntryShadowCollector(tmp_path / "entry_opportunities.jsonl")
    start = datetime(2026, 10, 19, 10, 0, tzinfo=IST)
    assert collector.register_option_pair(
        "signal-1",
        {"timestamp": start},
        {"token": "ce-token", "expiry": "19NOV2026"},
        {"token": "pe-token", "expiry": "19NOV2026"},
    )

    assert collector.expire_option_pairs(start + timedelta(minutes=5)) == set()
    assert collector.expire_option_pairs(start + timedelta(minutes=5, seconds=1)) == {
        "ce-token",
        "pe-token",
    }
    assert collector.active_option_tokens() == set()


def test_cancel_option_pair_returns_only_unshared_tokens(tmp_path):
    collector = CrudeEntryShadowCollector(tmp_path / "entry_opportunities.jsonl")
    start = datetime(2026, 10, 19, 10, 0, tzinfo=IST)
    contracts = (
        {"token": "ce-token", "expiry": "19NOV2026"},
        {"token": "pe-token", "expiry": "19NOV2026"},
    )
    assert collector.register_option_pair(
        "signal-1", {"timestamp": start}, *contracts
    )
    assert collector.register_option_pair(
        "signal-2", {"timestamp": start}, *contracts
    )

    assert collector.cancel_option_pair("signal-1") == set()
    assert collector.active_option_tokens() == {"ce-token", "pe-token"}
    assert collector.cancel_option_pair("signal-2") == {"ce-token", "pe-token"}
    assert collector.active_option_tokens() == set()


def test_training_sheet_sink_reports_failed_writes():
    sink = PpoTrainingSheetSink(lambda row: False)
    sink.submit({"Signal ID": "signal-1"})
    sink.close()
