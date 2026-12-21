"""Lightweight request tracing: every request gets a trace id and timed spans, appended to a JSONL file.

Each line looks like {"trace_id": ..., "spans": [{"name": "retrieve", "ms": 12.3, ...}], ...}
so latency per stage can be analysed with pandas or shipped to any log/observability backend.
"""

from __future__ import annotations

import json
import logging
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Trace:
    name: str
    trace_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    spans: list[dict] = field(default_factory=list)
    attrs: dict = field(default_factory=dict)
    started: float = field(default_factory=time.time)

    @contextmanager
    def span(self, name: str, **attrs):
        t0 = time.perf_counter()
        rec = {"name": name, **attrs}
        try:
            yield rec
            rec["status"] = "ok"
        except Exception as e:
            rec["status"] = "error"
            rec["error"] = f"{type(e).__name__}: {e}"
            raise
        finally:
            rec["ms"] = round((time.perf_counter() - t0) * 1000, 2)
            self.spans.append(rec)

    def latency(self) -> dict[str, float]:
        return {s["name"]: s["ms"] for s in self.spans}

    def to_dict(self) -> dict:
        return {
            "trace_id": self.trace_id,
            "name": self.name,
            "started": self.started,
            "attrs": self.attrs,
            "spans": self.spans,
            "total_ms": round(sum(s["ms"] for s in self.spans), 2),
        }

    def export(self, path: str | Path | None) -> bool:
        """Append the trace to ``path``. Never raises: losing a log line must not fail the user's request."""
        if not path:
            return False
        try:
            p = Path(path)
            p.parent.mkdir(parents=True, exist_ok=True)
            with p.open("a", encoding="utf-8") as f:
                f.write(json.dumps(self.to_dict()) + "\n")
            return True
        except OSError as e:
            logging.getLogger("studylens.tracing").warning("could not write trace to %s: %s", path, e)
            return False
