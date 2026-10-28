from pathlib import Path

from app.observability.store import TraceStore


def test_upsert_trace_merges_fields_across_calls(tmp_path: Path) -> None:
    store = TraceStore(tmp_path / "traces.db")

    store.upsert_trace("trace_1", chat_id=42, started_at=100.0)
    store.upsert_trace("trace_1", user_input="hello", model="gpt-oss:20b", pruned=False)
    store.upsert_trace("trace_1", final_response="hi there", ended_at=103.5)

    trace = store.latest_trace(42)
    assert trace is not None
    assert trace["trace_id"] == "trace_1"
    assert trace["chat_id"] == 42
    assert trace["started_at"] == 100.0
    assert trace["ended_at"] == 103.5
    assert trace["user_input"] == "hello"
    assert trace["final_response"] == "hi there"
    assert trace["model"] == "gpt-oss:20b"
    assert trace["pruned"] == 0
    assert trace["flagged"] == 0
    assert trace["exported"] == 0

    store.close()


def test_upsert_trace_does_not_null_out_existing_values(tmp_path: Path) -> None:
    store = TraceStore(tmp_path / "traces.db")
    store.upsert_trace("trace_1", chat_id=1, user_input="first")
    store.upsert_trace("trace_1", final_response="answer")

    trace = store.latest_trace(1)
    assert trace is not None
    assert trace["user_input"] == "first"
    assert trace["final_response"] == "answer"

    store.close()


def test_insert_span_and_spans_for(tmp_path: Path) -> None:
    store = TraceStore(tmp_path / "traces.db")
    store.upsert_trace("trace_1", chat_id=1, started_at=1.0)
    store.insert_span(
        span_id="span_1",
        trace_id="trace_1",
        parent_id=None,
        kind="function",
        name="search_memory",
        started_at=1.0,
        ended_at=1.4,
        input='{"query": "japan"}',
        output='{"results": []}',
        tokens_in=None,
        tokens_out=None,
        error=None,
    )
    store.insert_span(
        span_id="span_2",
        trace_id="trace_1",
        parent_id="span_1",
        kind="generation",
        name="gpt-oss:20b",
        started_at=1.4,
        ended_at=2.0,
        tokens_in=100,
        tokens_out=20,
    )

    spans = store.spans_for("trace_1")
    assert [s["span_id"] for s in spans] == ["span_1", "span_2"]
    assert spans[0]["kind"] == "function"
    assert spans[1]["tokens_in"] == 100

    store.close()


def test_mark_flagged_picks_most_recent_trace_for_chat(tmp_path: Path) -> None:
    store = TraceStore(tmp_path / "traces.db")
    store.upsert_trace("trace_old", chat_id=7, started_at=1.0)
    store.upsert_trace("trace_new", chat_id=7, started_at=2.0)

    flagged_id = store.mark_flagged(7)
    assert flagged_id == "trace_new"

    trace = store.latest_trace(7)
    assert trace is not None
    assert trace["flagged"] == 1

    store.close()


def test_mark_flagged_returns_none_when_no_trace(tmp_path: Path) -> None:
    store = TraceStore(tmp_path / "traces.db")
    assert store.mark_flagged(999) is None
    store.close()


def test_flagged_unexported_and_mark_exported(tmp_path: Path) -> None:
    store = TraceStore(tmp_path / "traces.db")
    store.upsert_trace("trace_1", chat_id=1, started_at=1.0)
    store.upsert_trace("trace_2", chat_id=1, started_at=2.0)
    store.mark_flagged(1)  # flags trace_2 (most recent)

    pending = store.flagged_unexported()
    assert len(pending) == 1
    assert pending[0]["trace_id"] == "trace_2"

    store.mark_exported("trace_2")
    assert store.flagged_unexported() == []

    store.close()


def test_purge_older_than(tmp_path: Path) -> None:
    import time

    store = TraceStore(tmp_path / "traces.db")
    old_ts = time.time() - (100 * 86400)
    store.upsert_trace("trace_old", chat_id=1, started_at=old_ts)
    store.upsert_trace("trace_new", chat_id=1, started_at=time.time())

    store.purge_older_than(60)

    assert store.latest_trace(1) is not None
    assert store.latest_trace(1)["trace_id"] == "trace_new"

    store.close()


def test_write_exceptions_are_swallowed(tmp_path: Path) -> None:
    """A failing write must never raise -- tracing must not break a user turn."""
    store = TraceStore(tmp_path / "traces.db")
    store.close()  # closed connection -> subsequent writes raise internally

    store.upsert_trace("trace_1", chat_id=1)  # should not raise
    store.insert_span(
        span_id="s1", trace_id="trace_1", parent_id=None, kind="function",
        name="x", started_at=1.0, ended_at=2.0,
    )  # should not raise
    assert store.mark_flagged(1) is None
    assert store.latest_trace(1) is None
