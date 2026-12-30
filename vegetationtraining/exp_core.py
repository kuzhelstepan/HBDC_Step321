"""Core of the restartable experiment runner: config, state, lock, pause, logging, progress."""
from __future__ import annotations

import fcntl
import json
import os
import signal
import sys
import time
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RUNS_DIR = HERE / "runs"
DEFAULT_EXP_ID = "vri_hindcast_v1"

DEFAULTS = dict(
    seed=42,
    max_polygons=None,
    anchors_per_target=2,
    targets=["bclcs_l2", "bclcs_l4", "opening", "crown_closure", "proj_height_1", "basal_area",
             "live_stand_vol_125", "proj_age_1"],
    sample_path=None,
    labels_path=None,
    landsat_path=None,
    models_from=None,
    train_years=[2012, 2023],
    backtest_years=[2002, 2011],
    min_backtest_anchor=2012,
    final_years=[2002, 2023],
    hindcast_years=[1984, 2001],
    hindcast_anchor=2002,
    rounds=800,
    learning_rate=0.05,
    early_stopping_rounds=50,
    num_leaves=63,
    min_data_in_leaf=100,
    checkpoint_every=50,
    gate_min_f1_gain=0.03,
    low_clear_obs=2,
    threads=0,
)

_STOP = {"flag": False, "count": 0}


class Paused(Exception):
    """Raised at a safe point when a pause was requested."""


def _on_signal(signum, frame):
    _STOP["count"] += 1
    if _STOP["count"] >= 2:
        raise KeyboardInterrupt
    _STOP["flag"] = True


def install_signal_handlers():
    signal.signal(signal.SIGINT, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)


def now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def fmt_dur(sec) -> str:
    if sec is None:
        return "?"
    sec = int(sec)
    h, r = divmod(sec, 3600)
    m, s = divmod(r, 60)
    if h:
        return f"{h}h{m:02d}m"
    if m:
        return f"{m}m{s:02d}s"
    return f"{s}s"


def atomic_write_text(path: Path, text: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def atomic_json(path: Path, obj):
    atomic_write_text(path, json.dumps(obj, indent=2, default=str))


def atomic_parquet(df, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, path)


def is_locked(lock_path: Path) -> bool:
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(lock_path, os.O_RDWR | os.O_CREAT)
    try:
        fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
        fcntl.flock(fd, fcntl.LOCK_UN)
        return False
    except BlockingIOError:
        return True
    finally:
        os.close(fd)


class Run:
    def __init__(self, exp_id: str):
        self.exp_id = exp_id
        self.dir = RUNS_DIR / exp_id
        self.config_path = self.dir / "config.json"
        self.state_path = self.dir / "state.json"
        self.log_path = self.dir / "run.log"
        self.pause_path = self.dir / "PAUSE"
        self.lock_path = self.dir / "run.lock"
        self._lock_fd = None
        self._last_progress_write = 0.0
        self.cfg: dict = {}
        self.state: dict = {"run": {}, "units": {}}
        self._data = None
        if self.config_path.exists():
            self.cfg = json.loads(self.config_path.read_text())
        if self.state_path.exists():
            self.state = json.loads(self.state_path.read_text())

    def exists(self) -> bool:
        return self.config_path.exists()

    def init(self, overrides: dict):
        cfg = {**DEFAULTS, **{k: v for k, v in overrides.items() if v is not None}}
        cfg["exp_id"] = self.exp_id
        cfg["created"] = now()
        self.dir.mkdir(parents=True, exist_ok=True)
        atomic_json(self.config_path, cfg)
        self.cfg = cfg
        self.state = {"run": {"status": "initialized"}, "units": {}}
        self.save_state()

    def check_frozen(self, overrides: dict):
        bad = {k: v for k, v in overrides.items() if v is not None and self.cfg.get(k) != v}
        if bad:
            raise SystemExit(
                f"Config is frozen for existing run '{self.exp_id}'. Conflicting options: {bad}.\n"
                "Use a new --exp-id, or edit config.json and `reset --from-stage <stage>`."
            )

    # state / log -----------------------------------------------------------
    def save_state(self):
        self.state["run"]["updated"] = now()
        atomic_json(self.state_path, self.state)

    def log(self, msg: str):
        line = f"[{now()}] {msg}"
        self.dir.mkdir(parents=True, exist_ok=True)
        with open(self.log_path, "a") as f:
            f.write(line + "\n")
        if sys.stdout.isatty():
            print(line, flush=True)

    def progress(self, unit: str, done, total, detail: str = "", force: bool = False):
        t = time.time()
        if not force and t - self._last_progress_write < 3:
            return
        self._last_progress_write = t
        self.state["run"]["progress"] = {
            "unit": unit, "done": done, "total": total, "detail": detail, "at": now(),
        }
        self.save_state()

    # pause / lock ----------------------------------------------------------
    def acquire_lock(self):
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(self.lock_path, os.O_RDWR | os.O_CREAT)
        for _ in range(10):
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                self._lock_fd = fd
                return
            except BlockingIOError:
                time.sleep(0.3)
        os.close(fd)
        raise SystemExit(f"Experiment '{self.exp_id}' is already running (lock held).")

    def release_lock(self):
        if self._lock_fd is not None:
            fcntl.flock(self._lock_fd, fcntl.LOCK_UN)
            os.close(self._lock_fd)
            self._lock_fd = None

    def pause_requested(self) -> bool:
        return _STOP["flag"] or self.pause_path.exists()

    def check_pause(self):
        if self.pause_requested():
            raise Paused

    def is_running(self) -> bool:
        return is_locked(self.lock_path)

    # unit bookkeeping ------------------------------------------------------
    def unit_state(self, key: str) -> dict:
        return self.state["units"].get(key, {})

    def unit_done(self, key: str, outputs) -> bool:
        st = self.unit_state(key)
        return st.get("status") == "done" and all((self.dir / o).exists() for o in outputs)

    def mark(self, key: str, **fields):
        u = self.state["units"].setdefault(key, {})
        u.update(fields)
        self.save_state()
