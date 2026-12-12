"""Batch sampled futures observations to a dedicated Google Sheets tab."""

from __future__ import annotations

import logging
import math
import queue
import threading
import time
import uuid
from datetime import datetime, timedelta
from typing import Any
from zoneinfo import ZoneInfo

import gspread

logger = logging.getLogger("crude_ppo_paper")
IST = ZoneInfo("Asia/Kolkata")
WORKSHEET_TITLE = "PPO_Futures_Samples"
HEADERS = ["Timestamp", "Price", "ATR", "Token", "Session ID"]
V2_WORKSHEET_TITLE = "PPO_Futures_Samples_v2"
V2_HEADERS = [
    "Timestamp", "Open", "High", "Low", "Close", "ATR", "Volume", "OI",
    "OI_change", "Token", "Session ID", "Sample Seconds", "Jump Flag", "Gap Flag",
]
SAMPLE_SECONDS = 10
V2_MIN_SAMPLE_SECONDS = 10
V2_MAX_SAMPLE_SECONDS = 30
V2_MOVE_THRESHOLD_ATR = 0.25
FLUSH_SECONDS = 30
BATCH_SIZE = 200
QUEUE_SIZE = 10000


class FuturesSheetStore:
    def __init__(self, schema_version: int = 1) -> None:
        if schema_version not in {1, 2}:
            raise ValueError("schema_version must be 1 or 2")
        self.schema_version = schema_version
        self.worksheet_title = WORKSHEET_TITLE if schema_version == 1 else V2_WORKSHEET_TITLE
        self.headers = HEADERS if schema_version == 1 else V2_HEADERS
        self._worksheet = None
        self._cleanup_day = None

    def _get_worksheet(self):
        if self._worksheet is None:
            from sheets_logger import get_gspread_client

            book = get_gspread_client().open("Crude_Algo_Trade_Logs")
            try:
                sheet = book.worksheet(self.worksheet_title)
            except gspread.exceptions.WorksheetNotFound:
                sheet = book.add_worksheet(
                    title=self.worksheet_title, rows=1000, cols=len(self.headers)
                )
            headers = sheet.row_values(1)
            if not headers:
                sheet.update(values=[self.headers], range_name="A1")
            elif headers != self.headers:
                raise ValueError(
                    f"{self.worksheet_title} has unexpected headers; refusing to alter it"
                )
            self._worksheet = sheet
        return self._worksheet

    def _cleanup(self, sheet, now: datetime) -> None:
        day = now.astimezone(IST).date()
        if self._cleanup_day == day:
            return
        cutoff = day - timedelta(days=59)
        ranges: list[tuple[int, int]] = []
        invalid = 0
        for row_number, value in enumerate(sheet.col_values(1)[1:], start=2):
            try:
                timestamp = datetime.fromisoformat(value)
                if timestamp.tzinfo is None:
                    raise ValueError("timestamp has no timezone")
                expired = timestamp.astimezone(IST).date() < cutoff
            except (TypeError, ValueError):
                invalid += 1
                continue
            if expired:
                if ranges and ranges[-1][1] == row_number - 1:
                    ranges[-1] = (ranges[-1][0], row_number)
                else:
                    ranges.append((row_number, row_number))
        if invalid:
            logger.warning("PPO futures sheet has %d invalid timestamps; those rows were retained", invalid)
        for first, last in reversed(ranges):
            sheet.delete_rows(first, last)
        self._cleanup_day = day

    def append(self, rows: list[list[Any]]) -> None:
        sheet = self._get_worksheet()
        self._cleanup(sheet, datetime.now(IST))
        sheet.append_rows(rows, value_input_option="RAW")


class MoveSampleTrigger:
    """Trigger at a minimum interval on ATR movement, or unconditionally at the maximum."""

    def __init__(
        self,
        min_interval_seconds: float = V2_MIN_SAMPLE_SECONDS,
        max_interval_seconds: float = V2_MAX_SAMPLE_SECONDS,
        move_threshold_atr: float = V2_MOVE_THRESHOLD_ATR,
    ):
        if (
            not all(math.isfinite(value) for value in (
                min_interval_seconds, max_interval_seconds, move_threshold_atr
            ))
            or min_interval_seconds <= 0
            or max_interval_seconds < min_interval_seconds
            or move_threshold_atr <= 0
        ):
            raise ValueError("invalid move-sampling intervals or threshold")
        self.min_interval_seconds = float(min_interval_seconds)
        self.max_interval_seconds = float(max_interval_seconds)
        self.move_threshold_atr = float(move_threshold_atr)
        self._anchor_time: datetime | None = None
        self._anchor_price: float | None = None

    def reset(self) -> None:
        self._anchor_time = None
        self._anchor_price = None

    def due(self, timestamp: datetime, price: float, atr: float | None) -> bool:
        if self._anchor_time is None or self._anchor_price is None:
            return True
        elapsed = (timestamp - self._anchor_time).total_seconds()
        if elapsed < self.min_interval_seconds:
            return False
        return (
            elapsed >= self.max_interval_seconds
            or (
                atr is not None
                and math.isfinite(float(atr))
                and float(atr) > 0
                and abs(float(price) - self._anchor_price)
                >= self.move_threshold_atr * float(atr)
            )
        )

    def commit(self, timestamp: datetime, price: float) -> None:
        self._anchor_time = timestamp
        self._anchor_price = float(price)

    def elapsed_seconds(self, timestamp: datetime) -> float:
        if self._anchor_time is None:
            return 0.0
        return max(0.0, (timestamp - self._anchor_time).total_seconds())


class FuturesTickRecorder:
    """Record legacy fixed samples or v2 move-triggered OHLC samples."""

    def __init__(
        self,
        token: str,
        store: FuturesSheetStore | None = None,
        *,
        schema_version: int = 1,
        min_interval_seconds: float = V2_MIN_SAMPLE_SECONDS,
        max_interval_seconds: float = V2_MAX_SAMPLE_SECONDS,
        move_threshold_atr: float = V2_MOVE_THRESHOLD_ATR,
    ):
        if schema_version not in {1, 2}:
            raise ValueError("schema_version must be 1 or 2")
        self.token = token
        self.schema_version = schema_version
        self.session_id = uuid.uuid4().hex
        self.store = store or FuturesSheetStore(schema_version)
        self._queue: queue.Queue[list[Any]] = queue.Queue(maxsize=QUEUE_SIZE)
        self._last_sample: datetime | None = None
        self._trigger = MoveSampleTrigger(
            min_interval_seconds, max_interval_seconds, move_threshold_atr
        )
        self._sample_open: float | None = None
        self._sample_high: float | None = None
        self._sample_low: float | None = None
        self._sample_volume = 0.0
        self._sample_oi: float | None = None
        self._sample_oi_change = 0.0
        self._sample_atr: float | None = None
        self._sample_jump = False
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._worker, name="ppo-futures-sheet", daemon=True)
        self._thread.start()

    def record(
        self,
        timestamp: datetime,
        price: float,
        atr: float | None,
        *,
        volume_delta: float = 0.0,
        oi: float | None = None,
        oi_change: float = 0.0,
        jump_flag: bool = False,
        gap_flag: bool = False,
        force_sample: bool = False,
    ) -> None:
        values = (float(price), float(volume_delta), float(oi_change))
        if not math.isfinite(values[0]) or values[0] <= 0:
            raise ValueError("sample price must be finite and positive")
        if not math.isfinite(values[1]) or values[1] < 0 or not math.isfinite(values[2]):
            raise ValueError("sample volume and OI change must be finite; volume cannot be negative")
        oi_value = None if oi is None else float(oi)
        if oi_value is not None and (not math.isfinite(oi_value) or oi_value < 0):
            raise ValueError("OI must be finite and non-negative")

        if self.schema_version == 1:
            if self._last_sample is not None and (
                timestamp - self._last_sample
            ).total_seconds() < SAMPLE_SECONDS:
                return
            row = [
                timestamp.isoformat(), price, "" if atr is None else atr,
                self.token, self.session_id,
            ]
            self._enqueue(row, timestamp)
            return

        if self._sample_open is None:
            self._start_v2_sample(timestamp, price, atr, oi_value)
            self._sample_volume = values[1]
            self._sample_oi_change = values[2]
            self._trigger.commit(timestamp, price)
            return

        self._sample_high = max(float(self._sample_high), price)
        self._sample_low = min(float(self._sample_low), price)
        self._sample_volume += values[1]
        self._sample_oi = oi_value if oi_value is not None else self._sample_oi
        self._sample_oi_change += values[2]
        self._sample_atr = atr
        self._sample_jump = self._sample_jump or bool(jump_flag)
        if force_sample or self._trigger.due(timestamp, price, atr):
            elapsed = self._trigger.elapsed_seconds(timestamp)
            row = [
                timestamp.isoformat(),
                self._sample_open,
                self._sample_high,
                self._sample_low,
                price,
                "" if self._sample_atr is None else self._sample_atr,
                self._sample_volume,
                "" if self._sample_oi is None else self._sample_oi,
                self._sample_oi_change,
                self.token,
                self.session_id,
                elapsed,
                self._sample_jump,
                bool(gap_flag),
            ]
            self._enqueue(row, timestamp)
            self._start_v2_sample(timestamp, price, atr, oi_value)
            self._trigger.commit(timestamp, price)

    def reset_v2_window(self) -> None:
        if self.schema_version != 2:
            return
        self._trigger.reset()
        self._sample_open = self._sample_high = self._sample_low = None
        self._sample_volume = 0.0
        self._sample_oi = None
        self._sample_oi_change = 0.0
        self._sample_atr = None
        self._sample_jump = False

    def _start_v2_sample(
        self, timestamp: datetime, price: float, atr: float | None, oi: float | None
    ) -> None:
        self._sample_open = self._sample_high = self._sample_low = float(price)
        self._sample_volume = 0.0
        self._sample_oi = oi
        self._sample_oi_change = 0.0
        self._sample_atr = atr
        self._sample_jump = False

    def _enqueue(self, row: list[Any], timestamp: datetime) -> None:
        try:
            self._queue.put_nowait(row)
        except queue.Full:
            logger.error("PPO futures sheet queue full; sample at %s was not recorded", timestamp.isoformat())
            return
        self._last_sample = timestamp

    def _worker(self) -> None:
        batch: list[list[Any]] = []
        next_flush = time.monotonic() + FLUSH_SECONDS
        while not self._stop.is_set() or not self._queue.empty() or batch:
            timeout = min(1.0, max(0.0, next_flush - time.monotonic()))
            if len(batch) < BATCH_SIZE:
                try:
                    batch.append(self._queue.get(timeout=0 if self._stop.is_set() else timeout))
                except queue.Empty:
                    pass
            if batch and (
                len(batch) >= BATCH_SIZE
                or time.monotonic() >= next_flush
                or (self._stop.is_set() and self._queue.empty())
            ):
                try:
                    self.store.append(batch)
                except Exception:
                    logger.exception(
                        "PPO futures sheet batch failed; retaining %d samples for retry "
                        "(an ambiguous append failure may produce duplicates)", len(batch)
                    )
                    if self._stop.wait(FLUSH_SECONDS):
                        logger.error("PPO futures sheet shutdown could not flush %d samples", len(batch) + self._queue.qsize())
                        return
                else:
                    for _ in batch:
                        self._queue.task_done()
                    batch.clear()
                next_flush = time.monotonic() + FLUSH_SECONDS
            elif not batch and time.monotonic() >= next_flush:
                next_flush = time.monotonic() + FLUSH_SECONDS

    def close(self, timeout: float = 10.0) -> None:
        self._stop.set()
        self._thread.join(timeout=timeout)
        if self._thread.is_alive():
            logger.error("PPO futures sheet worker did not finish within %.1f seconds; queued samples may be lost", timeout)
