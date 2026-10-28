"""Import /bad-flagged production traces into benchmark task skeletons.

Usage (from repo root, with your normal .env in place):

    python -m bench.import_traces

Reads traces flagged via Telegram's /bad command that haven't been exported
yet, turns each into a task skeleton for bench/tasks.json-style regression
tests, and appends/merges them into bench/tasks_from_production.json. Traces
are marked exported=1 so a second run without new /bad flags is a no-op
(idempotent).

The generated `expected_tools` is only a starting point: it lists whatever
tools were actually called on the flagged turn, which is exactly the
behavior that was flagged as WRONG. A human must review and correct
`expected_tools` / add `expected_params` / `response_must_contain` before
these tasks are trustworthy regression tests.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

from app.config import get_settings
from app.observability import TraceStore

DEFAULT_OUT_PATH = Path("bench/tasks_from_production.json")


def _tools_called(spans: List[Dict[str, Any]]) -> List[str]:
    seen: List[str] = []
    for span in spans:
        if span.get("kind") != "function":
            continue
        name = span.get("name")
        if name and name not in seen:
            seen.append(name)
    return seen


def _trace_to_task(trace: Dict[str, Any], spans: List[Dict[str, Any]]) -> Dict[str, Any]:
    trace_id = str(trace["trace_id"])
    prefix = trace_id.replace("trace_", "")[:12]
    tools_called = _tools_called(spans)
    response = (trace.get("final_response") or "").strip()
    return {
        "id": f"flagged_{prefix}",
        "category": "from_production",
        "input": trace.get("user_input") or "",
        "expected_tools": list(tools_called),
        "_observed": {
            "tools_called": tools_called,
            "response_excerpt": response[:200],
        },
        "_TODO": "review expected_tools/params; observed behavior was flagged as BAD",
    }


def import_flagged_traces(store: TraceStore, out_path: Path) -> int:
    """Export flagged/unexported traces as task skeletons. Returns the count exported."""
    flagged = store.flagged_unexported()
    if not flagged:
        return 0

    existing: Dict[str, Any] = {}
    if out_path.exists():
        for task in json.loads(out_path.read_text(encoding="utf-8")):
            existing[task["id"]] = task

    for trace in flagged:
        spans = store.spans_for(str(trace["trace_id"]))
        task = _trace_to_task(trace, spans)
        existing[task["id"]] = task
        store.mark_exported(str(trace["trace_id"]))

    ordered = [existing[key] for key in sorted(existing)]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(ordered, ensure_ascii=False, indent=2), encoding="utf-8")
    return len(flagged)


def main() -> None:
    settings = get_settings()
    store = TraceStore(settings.traces_db_path)
    try:
        count = import_flagged_traces(store, DEFAULT_OUT_PATH)
    finally:
        store.close()

    if count == 0:
        print("No newly flagged traces to import.")
        return
    print(f"Imported {count} flagged trace(s) into {DEFAULT_OUT_PATH}")
    print(
        "Reminder: expected_tools/expected_params in the new tasks are only a "
        "starting point (what actually happened, which was flagged BAD) -- "
        "review and correct them before treating these as real regression tests."
    )


if __name__ == "__main__":
    main()
