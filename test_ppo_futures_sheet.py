from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import gspread
import pytest

from ppo_futures_sheet import (
    FuturesSheetStore,
    FuturesTickRecorder,
    HEADERS,
    V2_HEADERS,
    V2_WORKSHEET_TITLE,
    WORKSHEET_TITLE,
)


class FakeSheet:
    def __init__(self, headers=None, timestamps=None):
        self.headers = headers if headers is not None else HEADERS.copy()
        self.timestamps = timestamps or []
        self.deleted = []
        self.batches = []

    def row_values(self, row):
        assert row == 1
        return self.headers

    def col_values(self, column):
        assert column == 1
        return ["Timestamp"] + self.timestamps

    def update(self, *, range_name, values):
        assert range_name == "A1"
        self.headers = values[0]

    def delete_rows(self, first, last):
        self.deleted.append((first, last))
        del self.timestamps[first - 2:last - 1]

    def append_rows(self, rows, value_input_option):
        assert value_input_option == "RAW"
        self.batches.append([row.copy() for row in rows])


def test_cleanup_retains_60_days_and_preserves_invalid_or_other_rows(caplog):
    now = datetime(2026, 11, 11, 12, 0, tzinfo=timezone(timedelta(hours=5, minutes=30)))
    old = (now - timedelta(days=60)).isoformat()
    keep = (now - timedelta(days=59)).isoformat()
    sheet = FakeSheet(timestamps=[old, old, keep, "invalid", old, now.isoformat()])
    store = FuturesSheetStore()
    store._cleanup(sheet, now)
    assert sheet.deleted == [(6, 6), (2, 3)]
    assert sheet.timestamps == [keep, "invalid", now.isoformat()]
    assert "invalid timestamps" in caplog.text
    store._cleanup(sheet, now)
    assert len(sheet.deleted) == 2


@pytest.mark.parametrize("existing", [True, False])
def test_store_uses_only_dedicated_sheet_and_batches_rows(monkeypatch, existing):
    import sheets_logger

    sheet = FakeSheet(headers=HEADERS.copy() if existing else [])
    created = []

    class Book:
        def worksheet(self, title):
            assert title == WORKSHEET_TITLE
            if not existing:
                raise gspread.exceptions.WorksheetNotFound(title)
            return sheet

        def add_worksheet(self, title, rows, cols):
            created.append((title, rows, cols))
            return sheet

    monkeypatch.setattr(sheets_logger, "get_gspread_client", lambda: SimpleNamespace(open=lambda title: Book()))
    store = FuturesSheetStore()
    rows = [["2026-11-11T12:00:00+05:30", 8050, 17.2, "token", "session"]]
    store.append(rows)
    assert sheet.headers == HEADERS
    assert sheet.batches == [rows]
    assert bool(created) is not existing


def test_store_rejects_unexpected_existing_headers(monkeypatch):
    import sheets_logger

    sheet = FakeSheet(headers=["Timestamp", "Other"])
    book = SimpleNamespace(worksheet=lambda title: sheet)
    monkeypatch.setattr(sheets_logger, "get_gspread_client", lambda: SimpleNamespace(open=lambda title: book))
    with pytest.raises(ValueError, match="unexpected headers"):
        FuturesSheetStore().append([["sample"]])
    assert not sheet.deleted and not sheet.batches


def test_v2_store_uses_a_separate_tab_and_does_not_touch_legacy(monkeypatch):
    import sheets_logger

    legacy = FakeSheet(headers=HEADERS.copy())
    v2 = FakeSheet(headers=[])

    class Book:
        def worksheet(self, title):
            if title == WORKSHEET_TITLE:
                return legacy
            raise gspread.exceptions.WorksheetNotFound(title)

        def add_worksheet(self, title, rows, cols):
            assert title == V2_WORKSHEET_TITLE
            assert cols == len(V2_HEADERS)
            return v2

    monkeypatch.setattr(
        sheets_logger,
        "get_gspread_client",
        lambda: SimpleNamespace(open=lambda _title: Book()),
    )
    store = FuturesSheetStore(schema_version=2)
    sample = [["2026-11-11T10:00:10+05:30", 100, 101, 99, 100.5, 2, 15, 5000, 3, "T", "S", 10, False, False]]
    store.append(sample)

    assert v2.headers == V2_HEADERS
    assert v2.batches == [sample]
    assert legacy.batches == [] and legacy.headers == HEADERS


def test_recorder_samples_every_10_seconds_and_flushes_in_one_batch():
    sheet = FakeSheet()
    store = SimpleNamespace(append=lambda rows: sheet.append_rows(rows, "RAW"))
    recorder = FuturesTickRecorder("123", store)
    start = datetime(2026, 11, 11, 10, 0, tzinfo=timezone.utc)
    for seconds in (0, 1, 9, 10, 19, 20):
        recorder.record(start + timedelta(seconds=seconds), 8050 + seconds, None if seconds == 0 else 17.2)
    recorder.close()
    assert len(sheet.batches) == 1
    rows = sheet.batches[0]
    assert [row[1] for row in rows] == [8050, 8060, 8070]
    assert rows[0][2] == "" and rows[1][2] == 17.2
    assert all(row[3] == "123" and row[4] == rows[0][4] for row in rows)


def test_v2_recorder_aggregates_ohlc_and_uses_move_or_max_interval_trigger():
    sheet = FakeSheet(headers=V2_HEADERS.copy())
    store = SimpleNamespace(append=lambda rows: sheet.append_rows(rows, "RAW"))
    recorder = FuturesTickRecorder(
        "123",
        store,
        schema_version=2,
        min_interval_seconds=2,
        max_interval_seconds=5,
        move_threshold_atr=0.2,
    )
    start = datetime(2026, 11, 11, 10, 0, tzinfo=timezone.utc)
    recorder.record(start, 100, 10, volume_delta=1, oi=1000)
    recorder.record(start + timedelta(seconds=1), 101, 10, volume_delta=2, oi=1002, oi_change=2)
    recorder.record(start + timedelta(seconds=2), 102, 10, volume_delta=3, oi=1005, oi_change=3)
    recorder.record(start + timedelta(seconds=4), 102.5, 10, volume_delta=4, oi=1007, oi_change=2)
    recorder.record(start + timedelta(seconds=7), 102.4, 10, volume_delta=5, oi=1008, oi_change=1)
    recorder.close()

    rows = sheet.batches[0]
    assert len(rows) == 2
    first, second = rows
    assert first[1:5] == [100.0, 102.0, 100.0, 102.0]
    assert first[6:9] == [6.0, 1005.0, 5.0]
    assert first[11] == 2.0 and first[12:] == [False, False]
    assert second[1:5] == [102.0, 102.5, 102.0, 102.4]
    assert second[11] == 5.0


def test_move_trigger_respects_minimum_then_price_move_and_maximum():
    from ppo_futures_sheet import MoveSampleTrigger

    trigger = MoveSampleTrigger(10, 30, 0.25)
    start = datetime(2026, 11, 11, 10, 0, tzinfo=timezone.utc)
    assert trigger.due(start, 100, 10)
    trigger.commit(start, 100)
    assert not trigger.due(start + timedelta(seconds=9), 110, 10)
    assert trigger.due(start + timedelta(seconds=10), 102.5, 10)
    trigger.commit(start + timedelta(seconds=10), 102.5)
    assert trigger.due(start + timedelta(seconds=40), 102.5, 10)


def test_v2_recorder_can_force_flagged_jump_and_gap_samples():
    sheet = FakeSheet(headers=V2_HEADERS.copy())
    store = SimpleNamespace(append=lambda rows: sheet.append_rows(rows, "RAW"))
    recorder = FuturesTickRecorder("123", store, schema_version=2)
    start = datetime(2026, 11, 11, 10, 0, tzinfo=timezone.utc)
    recorder.record(start, 100, 10)
    recorder.record(
        start + timedelta(seconds=1),
        140,
        10,
        jump_flag=True,
        gap_flag=True,
        force_sample=True,
    )
    recorder.close()

    assert sheet.batches[0][0][-2:] == [True, True]


def test_failed_batch_is_logged_and_retried(monkeypatch, caplog):
    import threading
    import ppo_futures_sheet as module

    monkeypatch.setattr(module, "FLUSH_SECONDS", 0.05)
    completed = threading.Event()
    calls = []

    def append(rows):
        calls.append([row.copy() for row in rows])
        if len(calls) == 1:
            raise OSError("sheet unavailable")
        completed.set()

    recorder = FuturesTickRecorder("123", SimpleNamespace(append=append))
    recorder.record(datetime(2026, 11, 11, 10, 0, tzinfo=timezone.utc), 8050, 17.2)
    assert completed.wait(3)
    recorder.close()
    assert len(calls) == 2 and calls[0] == calls[1]
    assert "batch failed" in caplog.text
