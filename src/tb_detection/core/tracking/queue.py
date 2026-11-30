"""Lock-directory GPU job queue enforcing concurrency limits."""

from __future__ import annotations

import json
import os
import time
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class QueuedJob:
    """Metadata for a GPU queue submission."""

    job_id: str
    command: list[str]
    status: str
    created_utc: str
    pid: int | None = None


class JobQueue:
    """Lock-directory queue enforcing ``max_concurrent`` GPU jobs."""

    def __init__(
        self,
        queue_dir: Path | str = Path("results/.queue"),
        max_concurrent: int = 1,
    ) -> None:
        self.queue_dir = Path(queue_dir)
        self.max_concurrent = max(1, int(max_concurrent))
        self.jobs_dir = self.queue_dir / "jobs"
        self.locks_dir = self.queue_dir / "locks"
        self.jobs_dir.mkdir(parents=True, exist_ok=True)
        self.locks_dir.mkdir(parents=True, exist_ok=True)

    def submit(
        self, command: list[str], job_id: str | None = None
    ) -> QueuedJob:
        """Register a new job in the queue."""
        jid = job_id or f"job_{uuid.uuid4().hex[:8]}"
        job = QueuedJob(
            job_id=jid,
            command=list(command),
            status="queued",
            created_utc=datetime.now(timezone.utc).isoformat(),
            pid=os.getpid(),
        )
        (self.jobs_dir / f"{jid}.json").write_text(
            json.dumps(asdict(job), indent=2) + "\n", encoding="utf-8"
        )
        return job

    def acquire_slot(
        self, job_id: str, timeout_seconds: float = 0.0
    ) -> Path | None:
        """Atomically acquire one of ``max_concurrent`` lock slots."""
        deadline = time.monotonic() + timeout_seconds
        while True:
            for slot in range(self.max_concurrent):
                lock_path = self.locks_dir / f"slot_{slot}.lock"
                try:
                    fd = os.open(
                        str(lock_path),
                        os.O_CREAT | os.O_EXCL | os.O_WRONLY,
                    )
                    with os.fdopen(fd, "w", encoding="utf-8") as handle:
                        handle.write(f"{job_id}\n")
                    self._update_status(job_id, "running")
                    return lock_path
                except FileExistsError:
                    continue
            if time.monotonic() >= deadline:
                return None
            time.sleep(0.05)

    def release_slot(self, lock_path: Path | None, job_id: str) -> None:
        """Release an acquired lock slot and mark job complete."""
        if lock_path is not None and lock_path.exists():
            lock_path.unlink()
        self._update_status(job_id, "complete")

    def cancel(self, job_id: str) -> bool:
        """Mark a queued/running job as cancelled and remove any lock."""
        job_file = self.jobs_dir / f"{job_id}.json"
        if not job_file.is_file():
            return False
        self._update_status(job_id, "cancelled")
        for lock_file in self.locks_dir.glob("slot_*.lock"):
            if lock_file.read_text(encoding="utf-8").strip() == job_id:
                lock_file.unlink()
        return True

    def status(self) -> list[dict[str, Any]]:
        """List all tracked jobs and active lock slots."""
        jobs: list[dict[str, Any]] = []
        for path in sorted(self.jobs_dir.glob("*.json")):
            jobs.append(json.loads(path.read_text(encoding="utf-8")))
        return jobs

    def _update_status(self, job_id: str, status: str) -> None:
        job_file = self.jobs_dir / f"{job_id}.json"
        if not job_file.is_file():
            return
        data = json.loads(job_file.read_text(encoding="utf-8"))
        data["status"] = status
        job_file.write_text(
            json.dumps(data, indent=2) + "\n", encoding="utf-8"
        )
