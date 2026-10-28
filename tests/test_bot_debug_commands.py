from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from app.bot import (
    AGENT_RUNTIME_KEY,
    SETTINGS_KEY,
    WHITELIST_KEY,
    _format_debug_trace,
    bad_command,
    debug_command,
)
from app.observability.store import TraceStore


def _make_update_and_context(runtime, chat_id: int = 555):
    message = SimpleNamespace(
        chat_id=chat_id,
        text="/debug",
        date=None,
        id=1,
        from_user=SimpleNamespace(id=999),
        reply_text=AsyncMock(),
    )
    update = SimpleNamespace(effective_message=message, effective_user=message.from_user)
    context = SimpleNamespace(
        application=SimpleNamespace(
            bot_data={
                AGENT_RUNTIME_KEY: runtime,
                WHITELIST_KEY: set(),
                SETTINGS_KEY: SimpleNamespace(),
            }
        )
    )
    return update, context, message


class FakeRuntime:
    def __init__(self, trace_store):
        self._trace_store = trace_store

    def get_trace_store(self):
        return self._trace_store

    def log_message(self, *args, **kwargs) -> None:
        pass


def test_format_debug_trace_fits_within_telegram_limit() -> None:
    trace = {
        "started_at": 1782000000.0,
        "ended_at": 1782000003.8,
        "model": "gpt-oss:20b",
        "session_items_before": 41,
        "pruned": 0,
        "error": None,
    }
    spans = [
        {"kind": "function", "name": "search_memory", "input": '{"query": "japan trip"}',
         "output": "[]", "started_at": 1782000000.0, "ended_at": 1782000000.4, "error": None},
        {"kind": "function", "name": "web_search", "input": '{"query": "japan visa"}',
         "output": '{"results": [1,2,3,4,5]}', "started_at": 1782000000.4, "ended_at": 1782000002.3, "error": None},
        {"kind": "generation", "name": "gpt-oss:20b", "tokens_in": 3120, "tokens_out": 210,
         "started_at": 1782000002.3, "ended_at": 1782000003.8},
    ]

    text = _format_debug_trace(trace, spans)

    assert len(text) < 4096
    assert "model=gpt-oss:20b" in text
    assert "context: 41 items | pruned: no" in text
    assert "1. search_memory" in text
    assert "2. web_search" in text
    assert "tokens: 3120 in / 210 out" in text


@pytest.mark.asyncio
async def test_debug_command_reports_no_trace(tmp_path: Path) -> None:
    store = TraceStore(tmp_path / "traces.db")
    runtime = FakeRuntime(store)
    update, context, message = _make_update_and_context(runtime)

    await debug_command(update, context)

    message.reply_text.assert_awaited_once()
    assert "No trace" in message.reply_text.await_args.args[0]
    store.close()


@pytest.mark.asyncio
async def test_debug_command_formats_latest_trace(tmp_path: Path) -> None:
    store = TraceStore(tmp_path / "traces.db")
    store.upsert_trace("trace_1", chat_id=555, started_at=1.0, ended_at=2.0, model="gpt-oss:20b")
    runtime = FakeRuntime(store)
    update, context, message = _make_update_and_context(runtime, chat_id=555)

    await debug_command(update, context)

    message.reply_text.assert_awaited_once()
    sent = message.reply_text.await_args.args[0]
    assert "model=gpt-oss:20b" in sent
    store.close()


@pytest.mark.asyncio
async def test_bad_command_flags_latest_trace(tmp_path: Path) -> None:
    store = TraceStore(tmp_path / "traces.db")
    store.upsert_trace("trace_1", chat_id=555, started_at=1.0, user_input="what's the weather")
    runtime = FakeRuntime(store)
    update, context, message = _make_update_and_context(runtime, chat_id=555)

    await bad_command(update, context)

    message.reply_text.assert_awaited_once()
    sent = message.reply_text.await_args.args[0]
    assert "Flagged" in sent
    assert "what's the weather" in sent

    trace = store.latest_trace(555)
    assert trace is not None
    assert trace["flagged"] == 1
    store.close()


@pytest.mark.asyncio
async def test_bad_command_reports_no_trace(tmp_path: Path) -> None:
    store = TraceStore(tmp_path / "traces.db")
    runtime = FakeRuntime(store)
    update, context, message = _make_update_and_context(runtime)

    await bad_command(update, context)

    message.reply_text.assert_awaited_once()
    assert "No trace" in message.reply_text.await_args.args[0]
    store.close()
