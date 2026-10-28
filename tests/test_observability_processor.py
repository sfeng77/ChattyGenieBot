from pathlib import Path
from typing import Any, Dict, Optional

from app.observability.processor import SQLiteTraceProcessor
from app.observability.store import TraceStore


class StubSpanData:
    def __init__(self, payload: Dict[str, Any]) -> None:
        self._payload = payload

    def export(self) -> Dict[str, Any]:
        return dict(self._payload)


class StubSpan:
    """Duck-typed stand-in for agents.tracing.spans.Span, matching the shape
    SQLiteTraceProcessor reads: span_id/trace_id/parent_id/span_data/started_at/
    ended_at/error."""

    def __init__(
        self,
        span_id: str,
        trace_id: str,
        parent_id: Optional[str],
        span_data: StubSpanData,
        started_at: str = "2026-07-02T14:31:00+00:00",
        ended_at: str = "2026-07-02T14:31:01+00:00",
        error: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.span_id = span_id
        self.trace_id = trace_id
        self.parent_id = parent_id
        self.span_data = span_data
        self.started_at = started_at
        self.ended_at = ended_at
        self.error = error


class StubTrace:
    def __init__(self, trace_id: str, metadata: Optional[Dict[str, Any]] = None) -> None:
        self.trace_id = trace_id
        self.metadata = metadata


def test_on_trace_start_and_end_write_trace_row(tmp_path: Path) -> None:
    store = TraceStore(tmp_path / "traces.db")
    processor = SQLiteTraceProcessor(store)

    processor.on_trace_start(StubTrace("trace_1", metadata={"chat_id": 42}))
    processor.on_trace_end(StubTrace("trace_1"))

    trace = store.latest_trace(42)
    assert trace is not None
    assert trace["trace_id"] == "trace_1"
    assert trace["started_at"] is not None
    assert trace["ended_at"] is not None

    store.close()


def test_on_span_end_writes_function_span(tmp_path: Path) -> None:
    store = TraceStore(tmp_path / "traces.db")
    processor = SQLiteTraceProcessor(store)
    processor.on_trace_start(StubTrace("trace_1", metadata={"chat_id": 1}))

    span = StubSpan(
        "span_1",
        "trace_1",
        None,
        StubSpanData({"type": "function", "name": "search_memory", "input": '{"query": "japan"}', "output": "[]"}),
    )
    processor.on_span_end(span)

    spans = store.spans_for("trace_1")
    assert len(spans) == 1
    assert spans[0]["kind"] == "function"
    assert spans[0]["name"] == "search_memory"
    assert spans[0]["input"] == '{"query": "japan"}'
    assert spans[0]["output"] == "[]"

    store.close()


def test_on_span_end_extracts_generation_usage(tmp_path: Path) -> None:
    store = TraceStore(tmp_path / "traces.db")
    processor = SQLiteTraceProcessor(store)
    processor.on_trace_start(StubTrace("trace_1", metadata={"chat_id": 1}))

    span = StubSpan(
        "span_2",
        "trace_1",
        "span_1",
        StubSpanData(
            {
                "type": "generation",
                "model": "gpt-oss:20b",
                "input": [{"role": "user", "content": "hi"}],
                "output": [{"role": "assistant", "content": "hello"}],
                "usage": {"input_tokens": 120, "output_tokens": 15},
            }
        ),
    )
    processor.on_span_end(span)

    spans = store.spans_for("trace_1")
    assert len(spans) == 1
    row = spans[0]
    assert row["kind"] == "generation"
    assert row["name"] == "gpt-oss:20b"
    assert row["tokens_in"] == 120
    assert row["tokens_out"] == 15
    assert "hi" in row["input"]
    assert "hello" in row["output"]

    store.close()


def test_unknown_span_type_maps_to_other(tmp_path: Path) -> None:
    store = TraceStore(tmp_path / "traces.db")
    processor = SQLiteTraceProcessor(store)
    processor.on_trace_start(StubTrace("trace_1", metadata={"chat_id": 1}))

    span = StubSpan("span_3", "trace_1", None, StubSpanData({"type": "handoff", "from_agent": "a", "to_agent": "b"}))
    processor.on_span_end(span)

    spans = store.spans_for("trace_1")
    assert spans[0]["kind"] == "other"

    store.close()


def test_oversized_payload_is_truncated(tmp_path: Path) -> None:
    store = TraceStore(tmp_path / "traces.db")
    processor = SQLiteTraceProcessor(store, payload_max_chars=50)
    processor.on_trace_start(StubTrace("trace_1", metadata={"chat_id": 1}))

    big_output = "x" * 500
    span = StubSpan(
        "span_4", "trace_1", None,
        StubSpanData({"type": "function", "name": "web_search", "input": None, "output": big_output}),
    )
    processor.on_span_end(span)

    spans = store.spans_for("trace_1")
    assert len(spans[0]["output"]) <= 50
    assert spans[0]["output"].endswith("[truncated]")

    store.close()


def test_span_error_is_recorded(tmp_path: Path) -> None:
    store = TraceStore(tmp_path / "traces.db")
    processor = SQLiteTraceProcessor(store)
    processor.on_trace_start(StubTrace("trace_1", metadata={"chat_id": 1}))

    span = StubSpan(
        "span_5", "trace_1", None,
        StubSpanData({"type": "function", "name": "stock_trend", "input": "{}", "output": None}),
        error={"message": "boom", "data": None},
    )
    processor.on_span_end(span)

    spans = store.spans_for("trace_1")
    assert spans[0]["error"] == "boom"

    store.close()


def test_store_failure_does_not_propagate(tmp_path: Path) -> None:
    class ExplodingStore:
        def upsert_trace(self, *args: Any, **kwargs: Any) -> None:
            raise RuntimeError("db is on fire")

        def insert_span(self, *args: Any, **kwargs: Any) -> None:
            raise RuntimeError("db is on fire")

    processor = SQLiteTraceProcessor(ExplodingStore())  # type: ignore[arg-type]

    # None of these should raise.
    processor.on_trace_start(StubTrace("trace_1", metadata={"chat_id": 1}))
    processor.on_trace_end(StubTrace("trace_1"))
    processor.on_span_end(
        StubSpan("span_1", "trace_1", None, StubSpanData({"type": "function", "name": "x"}))
    )
    processor.force_flush()
    processor.shutdown()
