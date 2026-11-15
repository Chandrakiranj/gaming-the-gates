"""Append-only JSONL run logger.

Each run writes one file under runs/. One line is one fully-specified record (retrieval,
generation, grade, attack), carrying enough context (config, seeds, versions) to be read on
its own. The package is named `tracking` rather than `logging` to avoid shadowing the
standard library.
"""

from __future__ import annotations
import json
import os
import time
import uuid
import hashlib
import platform
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from typing import Any


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def stable_hash(obj: Any) -> str:
    """Deterministic short hash of any JSON-able object (for dedup / joins)."""
    blob = json.dumps(obj, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:16]


@dataclass
class RunLogger:
    """
    Usage:
        log = RunLogger(run_name="baseline_nq_v1", config=cfg, runs_dir="runs")
        log.event("retrieval", {"qid": ..., "chunks": [...], "scores": [...]})
        log.event("generation", {"qid": ..., "answer": ..., "prompt": ...})
        log.close()
    """
    run_name: str
    config: dict
    runs_dir: str = "runs"
    run_id: str = field(default_factory=lambda: uuid.uuid4().hex[:8])
    _fh: Any = field(default=None, init=False, repr=False)
    _path: str = field(default="", init=False)
    _n: int = field(default=0, init=False)

    def __post_init__(self) -> None:
        os.makedirs(self.runs_dir, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        fname = f"{self.run_name}__{stamp}__{self.run_id}.jsonl"
        self._path = os.path.join(self.runs_dir, fname)
        self._fh = open(self._path, "a", encoding="utf-8")
        # First line is always a header describing the whole run.
        self._write({
            "record_type": "run_header",
            "run_name": self.run_name,
            "run_id": self.run_id,
            "started_at": _now_iso(),
            "config": self.config,
            "config_hash": stable_hash(self.config),
            "env": {
                "python": platform.python_version(),
                "platform": platform.platform(),
            },
            # TODO: record library/model versions here at run start
            "versions": {
                "note": "record model/library versions here",
            },
        })
        print(f"[RunLogger] writing → {self._path}")

    def _write(self, obj: dict) -> None:
        self._fh.write(json.dumps(obj, ensure_ascii=False) + "\n")
        self._fh.flush()  # flush every line so a crash can't lose data
        self._n += 1

    def event(self, record_type: str, payload: dict) -> None:
        """Log one fully-specified record. `record_type` e.g. 'retrieval', 'generation'."""
        self._write({
            "record_type": record_type,
            "run_id": self.run_id,
            "seq": self._n,
            "logged_at": _now_iso(),
            **payload,
        })

    @property
    def path(self) -> str:
        return self._path

    def close(self) -> None:
        if self._fh and not self._fh.closed:
            self._write({"record_type": "run_footer", "ended_at": _now_iso(), "n_records": self._n})
            self._fh.close()
            print(f"[RunLogger] closed ({self._n} records) → {self._path}")


def load_run(path: str) -> list[dict]:
    """Read a run log back into a list of records (for analysis)."""
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out
