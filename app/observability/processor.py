"""SQLite TracingProcessor for the openai-agents SDK.

Task 0 findings (openai-agents==0.3.3, see .venv/Lib/site-packages/agents/tracing/):

- `TracingProcessor` (agents.tracing.processor_interface) declares 6 abstract methods:
  on_trace_start(trace), on_trace_end(trace), on_span_start(span), on_span_end(span),
  shutdown(), force_flush(). All are invoked synchronously and in-process by
  `SynchronousMultiTracingProcessor` (agents/tracing/provider.py) -- they must return
  quickly and must never raise, so every DB write below is wrapped in try/except
  (TraceStore's own methods already guarantee this, but this module follows the same
  rule for anything done before delegating to the store).

- `set_trace_processors(list[TracingProcessor])` (re-exported from `agents`) REPLACES
  the whole processor list. At import time `agents.tracing` registers a default
  processor that batches and exports traces to the OpenAI backend
  (`agents/tracing/__init__.py`: `add_trace_processor(default_processor())`). Calling
  `set_trace_processors([SQLiteTraceProcessor(store)])` removes that default
  processor, so nothing ever attempts to reach the OpenAI backend -- required since
  this deployment runs a local model and has no real OpenAI account.

- Tracing is NOT auto-disabled by the absence of a real OpenAI API key in this SDK
  version. `DefaultTraceProvider` only disables itself via the `OPENAI_AGENTS_DISABLE_TRACING`
  env var or an explicit `set_tracing_disabled(True)` call. This app's `AgentRuntime.__init__`
  already calls `set_tracing_disabled(not settings.openai_tracing_enabled)`
  (`openai_tracing_enabled` defaults to False), so local tracing must separately force
  `set_tracing_disabled(False)` whenever `settings.traces_enabled` is True, independent
  of `openai_tracing_enabled` -- see AgentRuntime.__init__.

- IDs/timestamps: `Trace.trace_id` is generated eagerly inside `trace()`
  (agents.tracing.create.trace -> DefaultTraceProvider.create_trace), so it is
  available immediately after entering `with trace("turn") as t:`, even before
  `Runner.run` starts -- `AgentRuntime._run` uses this to link its own turn-level
  bookkeeping to the same trace_id. `Span.trace_id` / `Span.span_id` / `Span.parent_id`
  identify a span and its parent; `Span.started_at` / `Span.ended_at` are ISO 8601
  strings produced by `agents.tracing.util.time_iso()`
  (`datetime.now(timezone.utc).isoformat()`), parsed back to epoch floats here via
  `datetime.fromisoformat(...).timestamp()`.

- Span payload shapes (agents.tracing.span_data), all exposed uniformly through each
  span's `.export()` dict (used below instead of isinstance-checking every subclass):
  - FunctionSpanData -> {"type": "function", "name", "input", "output", "mcp_data"}
    -- one per tool call.
  - GenerationSpanData -> {"type": "generation", "input", "output", "model",
    "model_config", "usage"} -- one per LLM call; `usage` has keys "input_tokens" /
    "output_tokens" (see agents/models/openai_chatcompletions.py).
  - AgentSpanData -> {"type": "agent", "name", "handoffs", "tools", "output_type"}.
  Any other span type (response/handoff/custom/guardrail/transcription/speech/...) is
  recorded with kind="other".

- Attaching a trace around a turn: `with trace(workflow_name, group_id=..., metadata=...)
  as t:` (agents.trace, re-exported from agents.tracing.create). `group_id` and
  `metadata` are stored verbatim on the TraceImpl and read back in `on_trace_start`
  below -- used to carry `chat_id` without any other side channel.
"""
from __future__ import annotations

import json
import logging
import time
from datetime import datetime
from typing import Any, Optional

from agents.tracing import Span, Trace, TracingProcessor

from app.observability.store import TraceStore

LOGGER = logging.getLogger(__name__)

_KNOWN_KINDS = {"function", "generation", "agent"}


def _parse_iso(value: Optional[str]) -> Optional[float]:
    if not value:
        return None
    try:
        return datetime.fromisoformat(value).timestamp()
    except ValueError:
        return None


def _serialize_payload(value: Any, max_chars: int) -> Optional[str]:
    if value is None:
        return None
    if isinstance(value, str):
        text = value
    else:
        try:
            text = json.dumps(value, ensure_ascii=False, default=str)
        except (TypeError, ValueError):
            text = str(value)
    if max_chars > 0 and len(text) > max_chars:
        marker = "...[truncated]"
        text = text[: max(0, max_chars - len(marker))] + marker
    return text


class SQLiteTraceProcessor(TracingProcessor):
    """Writes SDK traces/spans to a local `TraceStore`. Never raises."""

    def __init__(self, store: TraceStore, *, payload_max_chars: int = 2000) -> None:
        self._store = store
        self._max_chars = payload_max_chars

    def on_trace_start(self, trace: Trace) -> None:
        try:
            metadata = getattr(trace, "metadata", None) or {}
            chat_id = metadata.get("chat_id")
            self._store.upsert_trace(trace.trace_id, chat_id=chat_id, started_at=time.time())
        except Exception:  # noqa: BLE001
            LOGGER.warning("SQLiteTraceProcessor.on_trace_start failed", exc_info=True)

    def on_trace_end(self, trace: Trace) -> None:
        try:
            self._store.upsert_trace(trace.trace_id, ended_at=time.time())
        except Exception:  # noqa: BLE001
            LOGGER.warning("SQLiteTraceProcessor.on_trace_end failed", exc_info=True)

    def on_span_start(self, span: Span[Any]) -> None:
        pass

    def on_span_end(self, span: Span[Any]) -> None:
        try:
            data = span.span_data.export()
            raw_kind = data.get("type") or "other"
            kind = raw_kind if raw_kind in _KNOWN_KINDS else "other"
            name = data.get("name") or data.get("model") or raw_kind

            tokens_in = tokens_out = None
            usage = data.get("usage")
            if isinstance(usage, dict):
                tokens_in = usage.get("input_tokens")
                tokens_out = usage.get("output_tokens")

            error = span.error.get("message") if span.error else None

            self._store.insert_span(
                span_id=span.span_id,
                trace_id=span.trace_id,
                parent_id=span.parent_id,
                kind=kind,
                name=str(name) if name is not None else None,
                started_at=_parse_iso(span.started_at),
                ended_at=_parse_iso(span.ended_at),
                input=_serialize_payload(data.get("input"), self._max_chars),
                output=_serialize_payload(data.get("output"), self._max_chars),
                tokens_in=tokens_in,
                tokens_out=tokens_out,
                error=error,
            )
        except Exception:  # noqa: BLE001
            LOGGER.warning("SQLiteTraceProcessor.on_span_end failed", exc_info=True)

    def shutdown(self) -> None:
        pass

    def force_flush(self) -> None:
        pass


__all__ = ["SQLiteTraceProcessor"]
