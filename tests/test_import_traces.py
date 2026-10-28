import json
from pathlib import Path

from bench.import_traces import import_flagged_traces
from app.observability.store import TraceStore


def _seed_flagged_trace(store: TraceStore) -> None:
    store.upsert_trace(
        "trace_abc123",
        chat_id=555,
        started_at=1.0,
        ended_at=3.0,
        user_input="what's the weather in Tokyo tomorrow",
        final_response="It will be sunny in Tokyo tomorrow, based on last week's forecast.",
        model="gpt-oss:20b",
    )
    store.insert_span(
        span_id="span_1", trace_id="trace_abc123", parent_id=None, kind="function",
        name="web_search", started_at=1.0, ended_at=1.5,
        input='{"query": "tokyo weather"}', output='{"results": []}',
    )
    store.mark_flagged(555)


def test_import_creates_task_skeleton(tmp_path: Path) -> None:
    store = TraceStore(tmp_path / "traces.db")
    _seed_flagged_trace(store)
    out_path = tmp_path / "tasks_from_production.json"

    count = import_flagged_traces(store, out_path)
    assert count == 1

    tasks = json.loads(out_path.read_text(encoding="utf-8"))
    assert len(tasks) == 1
    task = tasks[0]
    assert task["id"] == "flagged_abc123"
    assert task["category"] == "from_production"
    assert task["input"] == "what's the weather in Tokyo tomorrow"
    assert task["expected_tools"] == ["web_search"]
    assert task["_observed"]["tools_called"] == ["web_search"]
    assert "review" in task["_TODO"].lower()

    store.close()


def test_import_is_idempotent(tmp_path: Path) -> None:
    store = TraceStore(tmp_path / "traces.db")
    _seed_flagged_trace(store)
    out_path = tmp_path / "tasks_from_production.json"

    first_count = import_flagged_traces(store, out_path)
    first_content = out_path.read_text(encoding="utf-8")

    second_count = import_flagged_traces(store, out_path)
    second_content = out_path.read_text(encoding="utf-8")

    assert first_count == 1
    assert second_count == 0
    assert first_content == second_content

    store.close()


def test_import_merges_with_existing_file(tmp_path: Path) -> None:
    out_path = tmp_path / "tasks_from_production.json"
    out_path.write_text(
        json.dumps([{"id": "flagged_zzz999", "category": "from_production", "input": "old task"}]),
        encoding="utf-8",
    )

    store = TraceStore(tmp_path / "traces.db")
    _seed_flagged_trace(store)

    import_flagged_traces(store, out_path)

    tasks = json.loads(out_path.read_text(encoding="utf-8"))
    ids = {task["id"] for task in tasks}
    assert ids == {"flagged_zzz999", "flagged_abc123"}

    store.close()
