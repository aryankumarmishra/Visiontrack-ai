import csv
import hashlib
import json
import os
import secrets
import sqlite3
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path

from fastapi import Header, HTTPException

from inference.engine import ROOT

DATA = Path(os.getenv("DATA_DIR", ROOT / ".visiontrack")).resolve()
DATA.mkdir(parents=True, exist_ok=True)


def admin(authorization: str = Header("")):
    expected = os.getenv("ADMIN_TOKEN", "")
    if not expected:
        raise HTTPException(503, "Operator features are disabled on this backend")
    if not secrets.compare_digest(authorization, "Bearer " + expected):
        raise HTTPException(403, "Operator token required")


def owner(x_session: str = Header(..., min_length=32, max_length=128)):
    return hashlib.sha256(x_session.encode()).hexdigest()


def db():
    conn = sqlite3.connect(DATA / "reports.sqlite", timeout=10)
    conn.execute(
        "CREATE TABLE IF NOT EXISTS reports (id TEXT PRIMARY KEY, owner TEXT, kind TEXT, created REAL, payload TEXT)"
    )
    return conn


def record(session, kind, payload):
    key = uuid.uuid4().hex
    with db() as conn:
        conn.execute(
            "DELETE FROM reports WHERE created < ?", (time.time() - 7 * 86400,)
        )
        conn.execute(
            "INSERT INTO reports VALUES (?,?,?,?,?)",
            (key, session, kind, time.time(), json.dumps(payload)),
        )
    return key


def reports(session):
    with db() as conn:
        rows = conn.execute(
            "SELECT id,kind,created,payload FROM reports WHERE owner=? ORDER BY created DESC LIMIT 100",
            (session,),
        ).fetchall()
    return [dict(id=i, kind=k, created=c, summary=json.loads(p)) for i, k, c, p in rows]


class TrainingJobs:
    def __init__(self):
        self.lock = threading.RLock()
        self.process = None
        self.current = None
        self.cancelled = False

    def start(self, dataset, options):
        with self.lock:
            if self.process and self.process.poll() is None:
                raise HTTPException(409, "A training job is already running")
            run_id = uuid.uuid4().hex
            target = DATA / "runs" / run_id
            target.mkdir(parents=True)
            cmd = [
                sys.executable,
                "-m",
                "training.run",
                "--data",
                str(dataset),
                "--output",
                str(target),
            ]
            for k, v in options.items():
                cmd += ["--" + k, str(v)]
            with (target / "train.log").open("w") as log:
                self.process = subprocess.Popen(
                    cmd, stdout=log, stderr=subprocess.STDOUT, cwd=ROOT
                )
            self.current, self.cancelled = run_id, False
            return self.status()

    def stop(self):
        with self.lock:
            if self.process and self.process.poll() is None:
                self.cancelled = True
                self.process.terminate()
                try:
                    self.process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait()
            return self.status()

    def status(self):
        with self.lock:
            if not self.current:
                return {"state": "idle", "history": []}
            code = self.process.poll()
            path = DATA / "runs" / self.current
            history = []
            if (path / "results.csv").exists():
                with (path / "results.csv").open() as handle:
                    for row in csv.DictReader(handle):
                        try:
                            history.append(
                                {k.strip(): float(v) for k, v in row.items()}
                            )
                        except (ValueError, TypeError):
                            pass
            state = (
                "running"
                if code is None
                else "cancelled"
                if self.cancelled
                else "succeeded"
                if code == 0
                else "failed"
            )
            return {
                "id": self.current,
                "state": state,
                "history": history,
                "exit_code": code,
                "checkpoints": [
                    p.name for p in sorted((path / "weights").glob("*.pt"))
                ],
            }


jobs = TrainingJobs()
