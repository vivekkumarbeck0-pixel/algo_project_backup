"""Angel One SmartStream (SmartWebSocketV2) live tick feed.

Ticks are pushed by the broker instead of polled, so every quote served from
here is one REST call the process does not have to spend against the Angel One
rate limit.
"""

from __future__ import annotations

import json
import logging
import os
import queue
import sys
import threading
import time
from datetime import datetime, time as datetime_time
from typing import Any, Dict, Optional, Tuple
from zoneinfo import ZoneInfo

from logger import get_logger

log = get_logger(__name__)


class AngelSmartWebSocketClient:
    """Thin wrapper around Angel One SmartWebSocketV2."""

    EXCHANGE_TYPE_MAP = {
        "NSE": 1,
        "NFO": 2,
        "BSE": 3,
        "BFO": 4,
        "MCX": 5,
        "NCX": 7,
        "CDS": 13,
    }
    SNAP_QUOTE_MODE = 3

    def __init__(
        self,
        api_key: str,
        client_code: str,
        feed_token: str,
        jwt_token: str = "",
        correlation_id: str = "algostream",
    ):
        self.api_key = api_key
        self.client_code = client_code
        self.feed_token = feed_token
        self.jwt_token = jwt_token
        self.correlation_id = correlation_id
        self.ws = None
        self.connected = False
        self.queue: queue.Queue = queue.Queue()
        self._open_event = threading.Event()
        self._connect_thread: Optional[threading.Thread] = None
        self._connect_lock = threading.Lock()
        self._SmartWebSocketV2 = None

    @staticmethod
    def _import_smart_websocket_v2():
        """Import SmartWebSocketV2 across SDK naming variants."""
        try:
            from SmartApi.smartWebSocketV2 import SmartWebSocketV2

            return SmartWebSocketV2
        except Exception:
            pass

        try:
            from smartapi.smartWebSocketV2 import SmartWebSocketV2

            return SmartWebSocketV2
        except Exception:
            pass

        try:
            import SmartAPI  # type: ignore

            sys.modules.setdefault("smartapi", SmartAPI)
            sys.modules.setdefault("SmartApi", SmartAPI)
            from SmartAPI.smartWebSocketV2 import SmartWebSocketV2  # type: ignore

            return SmartWebSocketV2
        except Exception:
            return None

    @staticmethod
    def _patch_on_close(cls) -> None:
        """Make SmartWebSocketV2._on_close accept websocket-client's 3 args.

        smartapi-python defines _on_close(self, wsapp) but websocket-client >= 1.0
        calls on_close(ws, status_code, message), so the SDK raised TypeError on
        every close and our on_close handler never ran.
        """
        original = getattr(cls, "_on_close", None)
        if original is None or getattr(original, "_algo_patched", False):
            return

        def _on_close(self, wsapp, *args):
            return original(self, wsapp)

        _on_close._algo_patched = True  # type: ignore[attr-defined]
        cls._on_close = _on_close

    def connect(self, timeout: float = 10.0, quiet: bool = False) -> bool:
        with self._connect_lock:
            return self._connect_locked(timeout, quiet)

    def _connect_locked(self, timeout: float, quiet: bool) -> bool:
        if getattr(self, "_limited_until", 0.0) > time.monotonic():
            return False

        if self._connect_thread is not None and self._connect_thread.is_alive():
            if self.connected:
                return True
            if not quiet:
                log.debug("Angel One websocket connection attempt is already running.")
            return False

        if self._SmartWebSocketV2 is None:
            self._SmartWebSocketV2 = self._import_smart_websocket_v2()

        if self._SmartWebSocketV2 is not None:
            self._patch_on_close(self._SmartWebSocketV2)

        if self._SmartWebSocketV2 is None:
            log.error(
                "Angel One SmartWebSocketV2 is not importable. Install smartapi-python in this Python environment."
            )
            return False

        # Drop the previous socket so stale SDK retry loops cannot race ours.
        old_ws = self.ws
        if old_ws is not None:
            try:
                old_ws.close_connection()
            except Exception:
                pass

        try:
            args = (self.jwt_token, self.api_key, self.client_code, self.feed_token)
            try:
                # Reconnects are owned by LiveTickStore; disable the SDK's own retry.
                self.ws = self._SmartWebSocketV2(*args, max_retry_attempt=0)
            except TypeError:
                self.ws = self._SmartWebSocketV2(*args)
            self._log_sdk_errors(self.ws)
            self.ws.on_open = self._on_open
            self.ws.on_data = self._on_message
            self.ws.on_message = self._on_message
            self.ws.on_error = self._on_error
            self.ws.on_close = self._on_close
        except Exception as exc:
            log.warning("Failed to initialize Angel One websocket client: %s", exc)
            self.connected = False
            return False

        # SmartWebSocketV2.connect() runs a blocking run_forever() loop, so it
        # must be driven from a background thread; we only wait here for the
        # on_open callback (or timeout) before returning control to the caller.
        self._open_event.clear()
        self._connect_thread = threading.Thread(target=self._run_forever, daemon=True)
        self._connect_thread.start()

        if not self._open_event.wait(timeout):
            if not quiet:
                log.warning("Angel One websocket did not open within %.0fs.", timeout)
            return False

        return True

    CONNECTION_LIMIT_COOLDOWN_SECONDS = 90.0

    def _log_sdk_errors(self, ws) -> None:
        # The SDK replaces the real transport/handshake error with "Connection closed".
        original_error = getattr(ws, "_on_error", None)
        if original_error is not None:

            def logged_error(wsapp, error):
                text = str(error)
                if "429" in text or "Connection Limit" in text:
                    self._limited_until = time.monotonic() + self.CONNECTION_LIMIT_COOLDOWN_SECONDS
                log.error("Angel One websocket transport/handshake error: %s", text[:300])
                return original_error(wsapp, error)

            ws._on_error = logged_error

        # websocket-client passes (wsapp, status, msg) but the SDK's _on_close takes only wsapp.
        original_close = getattr(ws, "_on_close", None)
        if original_close is not None:
            ws._on_close = lambda wsapp, *args: original_close(wsapp)

    def _run_forever(self):
        try:
            self.ws.connect()
        except Exception as exc:
            log.debug("Angel One websocket connection loop terminated: %s", exc)
            self.connected = False

    def _on_open(self, *args, **kwargs):
        self.connected = True
        self._open_event.set()
        log.info("Angel One SmartStream socket opened.")

    def _on_message(self, *args):
        # SmartWebSocketV2 invokes on_data/on_message with (wsapp, message);
        # message is always the final positional argument.
        message = args[-1] if args else None
        if isinstance(message, str):
            try:
                payload = json.loads(message)
            except json.JSONDecodeError:
                return
        else:
            payload = message

        if isinstance(payload, dict):
            self.queue.put(payload)

    def _on_error(self, *args):
        error = args[-1] if args else "unknown"
        self._log_socket_problem(f"RAW WEBSOCKET ERROR: {error}")
        self.connected = False
        self._open_event.clear()

    def _on_close(self, *args, **kwargs):
        self.connected = False
        self._open_event.clear()
        if len(args) >= 3:
            log.warning(
                "Angel One SmartStream socket closed (status=%s, reason=%s).",
                args[-2],
                args[-1],
            )
        else:
            log.info("Angel One SmartStream socket closed.")

    def _log_socket_problem(self, message: str):
        # Suppress identical repeats within 30s so retries don't flood the log.
        now = time.monotonic()
        last_msg, last_at = getattr(self, "_last_problem", (None, 0.0))
        if message == last_msg and now - last_at < 30.0:
            return
        self._last_problem = (message, now)
        log.error(message)

    def subscribe(self, token: str, exchange: str) -> bool:
        if self.ws is None or not self.connected:
            return False

        if LiveTickStore._is_after_equity_close() and str(exchange).upper() != "MCX":
            log.info("Skipping non-MCX websocket subscription for %s after 15:30 IST.", token)
            return False

        exchange_type = self.EXCHANGE_TYPE_MAP.get(str(exchange).upper())
        if exchange_type is None:
            log.warning("Unknown exchange '%s' for websocket subscription.", exchange)
            return False

        try:
            token_list = [{"exchangeType": exchange_type, "tokens": [str(token)]}]
            self.ws.subscribe(self.correlation_id, self.SNAP_QUOTE_MODE, token_list)
            return True
        except Exception as exc:
            if self.connected:
                log.debug("Subscription deferred for token %s on %s: %s", token, exchange, exc)
            return False

    def unsubscribe(self, token: str, exchange: str) -> bool:
        if self.ws is None or not self.connected:
            return False

        exchange_type = self.EXCHANGE_TYPE_MAP.get(str(exchange).upper())
        if exchange_type is None:
            return False

        try:
            token_list = [{"exchangeType": exchange_type, "tokens": [str(token)]}]
            self.ws.unsubscribe(self.correlation_id, self.SNAP_QUOTE_MODE, token_list)
            return True
        except Exception as exc:
            log.warning("Unable to unsubscribe token %s on %s: %s", token, exchange, exc)
            return False

    def close(self):
        if self.ws is not None:
            try:
                self.ws.close_connection()
            except Exception:
                pass
        self.connected = False
        self._open_event.clear()


class LiveTickStore:
    """Keeps the newest websocket tick per token so quotes skip the REST API."""

    def __init__(self, client: Any, correlation_id: str = "algostream"):
        self._client = client
        self._correlation_id = correlation_id
        self._stream: Optional[AngelSmartWebSocketClient] = None
        self._ticks: Dict[str, Dict[str, Any]] = {}
        self._subscribed: set[Tuple[str, str]] = set()
        self._lock = threading.Lock()
        self._consumer: Optional[threading.Thread] = None
        self._reconnect_thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._start_attempted = False
        self._reconnect_wakeup = threading.Event()
        self._last_session_refresh = 0.0
        self._last_tick_at = time.monotonic()
        self._watchdog_thread: Optional[threading.Thread] = None
        self._recovery_lock = threading.Lock()
        self._next_connect_attempt = 0.0
        self._listeners: list = []

    WATCHDOG_STALE_SECONDS = 90.0
    WATCHDOG_INTERVAL_SECONDS = 5.0
    RECOVERY_ATTEMPTS = 3
    RECONNECT_COOLDOWN_SECONDS = 90.0

    @staticmethod
    def _exchange_open(exchange: str, now: Optional[datetime] = None) -> bool:
        now = now or datetime.now(ZoneInfo("Asia/Kolkata"))
        if now.weekday() >= 5:
            return False
        current = now.time()
        if str(exchange).upper() == "MCX":
            return datetime_time(9, 0) <= current <= datetime_time(23, 30)
        return datetime_time(9, 15) <= current <= datetime_time(15, 30)

    def _market_open_for_subscriptions(self, now: Optional[datetime] = None) -> bool:
        with self._lock:
            exchanges = {exchange for _, exchange in self._subscribed}
        return any(self._exchange_open(exchange, now) for exchange in exchanges)

    def _watchdog_loop(self):
        while not self._stop_event.wait(self.WATCHDOG_INTERVAL_SECONDS):
            try:
                if not self._market_open_for_subscriptions():
                    self._last_tick_at = time.monotonic()  # no grace debt carried across closed hours
                    continue
                if not self.connected:
                    continue
                silent_for = time.monotonic() - self._last_tick_at
                if silent_for <= self.WATCHDOG_STALE_SECONDS:
                    continue
                log.error("Watchdog: no ticks for %.0fs during market hours; forcing re-login and stream rebuild.", silent_for)
                if not self._recover_stream():
                    log.error("Watchdog: stream recovery failed; background reconnect will continue after cooldown.")
            except Exception:
                log.exception("Watchdog iteration failed.")

    def _recover_stream(self) -> bool:
        """Fresh login, brand-new websocket, resubscribe. True once ticks can flow again."""
        with self._recovery_lock:
            from .login import AngelOneLogin

            for attempt in range(1, self.RECOVERY_ATTEMPTS + 1):
                if self._stop_event.is_set():
                    return True
                delay = self._next_connect_attempt - time.monotonic()
                if delay > 0 and self._stop_event.wait(delay):
                    return True
                try:
                    refreshed = AngelOneLogin.connect_from_env()
                    for name in ("api_key", "user_id", "feed_token", "access_token"):
                        value = getattr(refreshed, name, None)
                        if value:
                            setattr(self._client, name, value)

                    old_stream = self._stream
                    if old_stream is not None:
                        try:
                            old_stream.close()
                        except Exception:
                            log.exception("Could not close the stale Angel One websocket before recovery.")

                    new_stream = AngelSmartWebSocketClient(
                        api_key=getattr(self._client, "api_key", ""),
                        client_code=getattr(self._client, "user_id", ""),
                        feed_token=getattr(self._client, "feed_token", ""),
                        jwt_token=getattr(self._client, "access_token", ""),
                        correlation_id=self._correlation_id,
                    )
                    if new_stream.connect(timeout=15.0, quiet=True):
                        self._stream = new_stream
                        self._resubscribe_all()
                        self._last_tick_at = time.monotonic()  # grace window for first tick
                        log.info("Watchdog: stream rebuilt after fresh login (attempt %d).", attempt)
                        return True
                    new_stream.close()
                    log.warning("Watchdog: rebuilt websocket did not open (attempt %d).", attempt)
                except Exception:
                    log.exception("Watchdog: recovery attempt %d failed.", attempt)
                self._next_connect_attempt = time.monotonic() + self.RECONNECT_COOLDOWN_SECONDS
            return False

    @staticmethod
    def _fatal_exit(message: str) -> None:
        # sys.exit() in a non-main thread only ends that thread, so exit the process
        # with status 1 directly; Railway's ON_FAILURE policy then restarts it.
        log.critical(message)
        for handler in logging.getLogger().handlers:
            try:
                handler.flush()
            except Exception:
                pass
        os._exit(1)

    @property
    def connected(self) -> bool:
        return bool(self._stream and self._stream.connected)

    def start(self) -> bool:
        """Connect once; a failure degrades to REST rather than raising."""
        if self._start_attempted:
            return self.connected
        self._start_attempted = True

        api_key = getattr(self._client, "api_key", "")
        client_code = getattr(self._client, "user_id", "")
        feed_token = getattr(self._client, "feed_token", "")
        jwt_token = getattr(self._client, "access_token", "")

        if not all([api_key, client_code, feed_token, jwt_token]):
            log.info("SmartStream not started: broker session tokens unavailable; staying on REST.")
            return False

        self._stream = AngelSmartWebSocketClient(
            api_key=api_key,
            client_code=client_code,
            feed_token=feed_token,
            jwt_token=jwt_token,
            correlation_id=self._correlation_id,
        )
        try:
            connected = self._stream.connect()
        except Exception:
            log.exception("Initial SmartStream connect failed; background reconnect will retry.")
            connected = False
        if not connected:
            self._next_connect_attempt = time.monotonic() + self.RECONNECT_COOLDOWN_SECONDS

        self._consumer = threading.Thread(target=self._consume_loop, daemon=True)
        self._consumer.start()
        self._reconnect_thread = threading.Thread(
            target=self._reconnect_loop,
            name="angel-smartstream-reconnect",
            daemon=True,
        )
        self._reconnect_thread.start()
        self._last_tick_at = time.monotonic()
        self._watchdog_thread = threading.Thread(
            target=self._watchdog_loop,
            name="angel-smartstream-watchdog",
            daemon=True,
        )
        self._watchdog_thread.start()
        if connected:
            log.info("SmartStream live tick feed active; REST quote polling is now a fallback.")
        else:
            log.warning("SmartStream is offline; background reconnect has started.")
        return connected

    def _reconnect_loop(self):
        while not self._stop_event.is_set():
            try:
                self._reconnect_loop_inner()
            except Exception:
                log.exception("SmartStream reconnect loop crashed; restarting in 5s.")
                self._stop_event.wait(5.0)

    def _reconnect_loop_inner(self):
        failures = 0
        was_connected = self.connected
        while not self._stop_event.is_set():
            if self.connected:
                self._filter_after_equity_close()
                failures = 0
                was_connected = True
                self._reconnect_wakeup.wait(2.0)
                self._reconnect_wakeup.clear()
                continue

            if was_connected:
                self._next_connect_attempt = time.monotonic() + self.RECONNECT_COOLDOWN_SECONDS
                was_connected = False

            delay = max(0.0, self._next_connect_attempt - time.monotonic())
            self._reconnect_wakeup.wait(delay)
            self._reconnect_wakeup.clear()
            if self._stop_event.is_set() or self.connected:
                continue
            with self._recovery_lock:
                if self.connected or time.monotonic() < self._next_connect_attempt:
                    continue
                try:
                    if failures >= 3:
                        self._refresh_session_if_needed()
                    connected = self._stream.connect(timeout=10.0, quiet=True)
                except Exception:
                    log.exception("SmartStream reconnect attempt failed.")
                    connected = False
                if connected:
                    failures = 0
                    self._resubscribe_all()
                    log.info("SmartStream reconnected; active tokens resubscribed.")
                    continue
                failures += 1
                self._next_connect_attempt = time.monotonic() + self.RECONNECT_COOLDOWN_SECONDS
                log.warning(
                    "SmartStream reconnect attempt failed; retrying in at least %.0fs.",
                    self.RECONNECT_COOLDOWN_SECONDS,
                )

    def _refresh_session_if_needed(self):
        now = time.monotonic()
        if now - self._last_session_refresh < 300.0:
            return
        self._last_session_refresh = now
        try:
            from .login import AngelOneLogin

            refreshed = AngelOneLogin.connect_from_env()
            for name in ("api_key", "user_id", "feed_token", "access_token"):
                value = getattr(refreshed, name, None)
                if value:
                    setattr(self._client, name, value)
            self._stream.api_key = getattr(refreshed, "api_key", self._stream.api_key)
            self._stream.client_code = getattr(refreshed, "user_id", self._stream.client_code)
            self._stream.feed_token = getattr(refreshed, "feed_token", self._stream.feed_token)
            self._stream.jwt_token = getattr(refreshed, "access_token", self._stream.jwt_token)
            log.info("Angel One session refreshed before websocket retry.")
        except Exception as exc:
            log.debug("Angel One session refresh unavailable: %s", exc)

    def _resubscribe_all(self):
        self._filter_after_equity_close()
        with self._lock:
            tokens = tuple(self._subscribed)
        for token, exchange in tokens:
            if self._stop_event.is_set() or not self.connected:
                return
            try:
                subscribed = self._stream.subscribe(token, exchange)
            except Exception:
                subscribed = False
                log.exception(
                    "WebSocket resubscription failed for token %s on %s.",
                    token,
                    exchange,
                )
            if not subscribed:
                with self._lock:
                    self._subscribed.discard((token, exchange))
                self._reconnect_wakeup.set()

    @staticmethod
    def _is_after_equity_close(now: Optional[datetime] = None) -> bool:
        current = now or datetime.now(ZoneInfo("Asia/Kolkata"))
        if current.tzinfo is None:
            current = current.replace(tzinfo=ZoneInfo("Asia/Kolkata"))
        else:
            current = current.astimezone(ZoneInfo("Asia/Kolkata"))
        return current.time() >= datetime_time(15, 30)

    def _filter_after_equity_close(self, now: Optional[datetime] = None):
        if not self._is_after_equity_close(now):
            return

        with self._lock:
            removed = tuple(item for item in self._subscribed if item[1] != "MCX")
            self._subscribed.difference_update(removed)
            removed_tokens = {token for token, _ in removed}
            retained_tokens = {token for token, _ in self._subscribed}
            for token in removed_tokens - retained_tokens:
                self._ticks.pop(token, None)

        for token, exchange in removed:
            self._stream.unsubscribe(token, exchange)
        if removed:
            log.info("Filtered %d non-MCX websocket subscriptions after 15:30 IST.", len(removed))

    def _consume_loop(self):
        while not self._stop_event.is_set():
            try:
                payload = self._stream.queue.get(timeout=1.0)
            except queue.Empty:
                continue
            except Exception:
                continue
            self._store(payload)
            with self._lock:
                listeners = tuple(self._listeners)
            for listener in listeners:
                try:
                    listener(payload)
                except Exception:
                    log.exception("SmartStream tick listener failed.")

    def add_listener(self, listener: Any) -> None:
        """Receive every raw tick payload from the shared websocket."""
        with self._lock:
            if listener not in self._listeners:
                self._listeners.append(listener)

    def remove_listener(self, listener: Any) -> None:
        with self._lock:
            if listener in self._listeners:
                self._listeners.remove(listener)

    def unsubscribe(self, token: str, exchange: str) -> None:
        key = (str(token).strip(), str(exchange).upper())
        with self._lock:
            was_subscribed = key in self._subscribed
            self._subscribed.discard(key)
            self._ticks.pop(key[0], None)
        if was_subscribed and self._stream is not None:
            self._stream.unsubscribe(key[0], key[1])

    def _store(self, payload: Dict[str, Any]) -> None:
        self._last_tick_at = time.monotonic()
        token =  payload.get("token") or payload.get("symbolToken")
        if not token:
            return

        raw_ltp = payload.get("last_traded_price")
        if raw_ltp is None:
            return

        # SmartWebSocketV2 reports prices as paisa-scaled integers.
        ltp = float(raw_ltp) / 100.0
        if ltp <= 0:
            return

        record = {
            "ltp": ltp,
            "open_interest": float(payload.get("open_interest") or 0.0),
            "trade_volume": float(payload.get("volume_trade_for_the_day") or 0.0),
            "received_at": time.monotonic(),
        }
        with self._lock:
            self._ticks[str(token).strip()] = record

    def ensure_subscribed(self, token: str, exchange: str) -> bool:
        """Subscribe if needed; True when the token is actively subscribed."""
        if not self.connected or not token:
            return False

        key = (str(token).strip(), str(exchange).upper())
        if self._is_after_equity_close() and key[1] != "MCX":
            self._filter_after_equity_close()
            return False
        with self._lock:
            if key in self._subscribed:
                return True
            self._subscribed.add(key)

        try:
            subscribed = self._stream.subscribe(key[0], key[1])
        except Exception:
            subscribed = False
            log.exception(
                "WebSocket subscription failed for token %s on %s.",
                key[0],
                key[1],
            )
        if not subscribed:
            with self._lock:
                self._subscribed.discard(key)
            self._reconnect_wakeup.set()
        return subscribed

    def get(self, token: str, max_age: float) -> Optional[Dict[str, Any]]:
        with self._lock:
            record = self._ticks.get(str(token).strip())
        if record is None:
            return None
        if (time.monotonic() - record["received_at"]) > max_age:
            return None
        return record

    def get_price(self, token: str, max_age: float) -> Optional[float]:
        record = self.get(token, max_age)
        return record["ltp"] if record else None

    def stop(self):
        self._stop_event.set()
        self._reconnect_wakeup.set()
        if self._stream is not None:
            self._stream.close()


_shared_store: Optional[LiveTickStore] = None
_shared_store_lock = threading.Lock()


def get_shared_tick_store(client: Any = None) -> Optional[LiveTickStore]:
    """Process-wide LiveTickStore so every consumer shares one websocket and login.

    Angel One allows one feed session per account; a second socket or login
    invalidates the first. Callers must not stop() the returned store.
    """
    global _shared_store
    with _shared_store_lock:
        if _shared_store is not None and _shared_store._stream is not None:
            return _shared_store

        try:
            if client is None:
                from .login import AngelOneLogin

                client = AngelOneLogin.connect_from_env()

            store = LiveTickStore(client)
            store.start()
        except Exception:
            log.exception("Shared tick store unavailable (login/websocket failure); callers may retry.")
            return None
        if store._stream is None:
            return None  # broker tokens unavailable; a later call may retry
        _shared_store = store
        return store


def reset_shared_tick_store() -> None:
    """Stop and forget the shared store (shutdown and tests)."""
    global _shared_store
    with _shared_store_lock:
        store, _shared_store = _shared_store, None
    if store is not None:
        store.stop()
