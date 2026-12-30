#!/usr/bin/env python3
"""Restartable, trackable BC VRI hindcasting experiment.

  run_experiment.py run    [--exp-id ID] [--background] [--force-gate] [config options]
  run_experiment.py pause  [--exp-id ID] [--wait]
  run_experiment.py status [--exp-id ID] [--watch SEC] [--json]
  run_experiment.py reset  --from-stage STAGE --yes [--exp-id ID]
  run_experiment.py list

See EXPERIMENT_HANDBOOK.md section 9. State lives in vegetationtraining/runs/<exp-id>/.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
from dataclasses import dataclass
from typing import Callable

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))

from exp_core import (DEFAULT_EXP_ID, DEFAULTS, RUNS_DIR, Paused, Run, fmt_dur, install_signal_handlers, now)  # noqa: E402
from exp_data import pair_years, unit_audit, unit_pairs, unit_prep  # noqa: E402
from exp_final import gate_passed, unit_gate, unit_hindcast_merge, unit_hindcast_year  # noqa: E402
from exp_sites import unit_extend, unit_site_backtest  # noqa: E402
from exp_models import unit_baseline, unit_evaluate, unit_final_train, unit_train  # noqa: E402
from exp_data import TARGETS  # noqa: E402

STAGE_ORDER = ["audit", "prep", "pairs", "baseline", "train", "evaluate", "gate", "final_train", "hindcast", "sites"]
GATED_STAGES = {"final_train", "hindcast"}


@dataclass
class Unit:
    stage: str
    uid: str
    fn: Callable
    outputs: list

    @property
    def key(self):
        return f"{self.stage}/{self.uid}"


def site_plan(run: Run) -> list[Unit]:
    cfg = run.cfg
    h0, h1 = cfg["hindcast_years"]
    units = [Unit("prep", "all", unit_prep, ["prep/arrays.npz", "prep/samples.parquet", "prep/categories.json"])]
    units += [Unit("hindcast", f"h{y}", lambda r, y=y: unit_hindcast_year(r, y), [f"hindcast/hindcast_{y}.parquet"])
              for y in range(h0, h1 + 1)]
    units += [Unit("sites", "backtest", unit_site_backtest, ["sites/site_backtest_summary.csv"]),
              Unit("sites", "extend", unit_extend, [f"sites/vri_site_summary_extended_{h0}_2024.parquet"])]
    return units


def plan(run: Run) -> list[Unit]:
    cfg = run.cfg
    if cfg.get("models_from"):
        return site_plan(run)
    units = [
        Unit("audit", "all", unit_audit, ["audit/audit.json"]),
        Unit("prep", "all", unit_prep, ["prep/arrays.npz", "prep/samples.parquet", "prep/categories.json"]),
    ]
    units += [Unit("pairs", f"t{y}", lambda r, y=y: unit_pairs(r, y), [f"pairs/pairs_t{y}.parquet"])
              for y in pair_years(cfg)]
    units += [Unit("baseline", n, lambda r, n=n: unit_baseline(r, n), [f"baseline/{n}.json"]) for n in cfg["targets"]]
    units += [Unit("train", n, lambda r, n=n: unit_train(r, n), [f"train/{n}.txt", f"train/{n}.meta.json"])
              for n in cfg["targets"]]
    units += [Unit("evaluate", n, lambda r, n=n: unit_evaluate(r, n), [f"evaluate/{n}.json"]) for n in cfg["targets"]]
    units += [Unit("gate", "all", unit_gate, ["gate/gate.json", "report.md"])]
    units += [Unit("final_train", n, lambda r, n=n: unit_final_train(r, n),
                   [f"final_train/{n}.txt", f"final_train/{n}.meta.json"]) for n in cfg["targets"]]
    h0, h1 = cfg["hindcast_years"]
    units += [Unit("hindcast", f"h{y}", lambda r, y=y: unit_hindcast_year(r, y), [f"hindcast/hindcast_{y}.parquet"])
              for y in range(h0, h1 + 1)]
    units += [Unit("hindcast", "merge", unit_hindcast_merge, [f"hindcast/hindcast_vri_like_{h0}_{h1}.parquet"])]
    return units


# ---------------------------------------------------------------- run
def execute(run: Run, force_gate: bool) -> int:
    install_signal_handlers()
    run.acquire_lock()
    run.pause_path.unlink(missing_ok=True)
    run.state["run"].update(status="running", pid=os.getpid(), blocked=None, last_error=None)
    run.state["run"].setdefault("started", now())
    run.state["run"]["last_start"] = now()
    run.save_state()
    run.log(f"run start (force_gate={force_gate})")
    try:
        for u in plan(run):
            if run.unit_done(u.key, u.outputs):
                continue
            if u.stage in GATED_STAGES and not run.cfg.get("models_from") and not gate_passed(run, force_gate):
                run.state["run"].update(status="gate_failed", blocked=u.stage, current=None)
                run.log("gate failed: final_train/hindcast blocked (see report.md; override with --force-gate)")
                run.save_state()
                return 0
            run.check_pause()
            run.state["run"]["current"] = u.key
            run.mark(u.key, status="running", started=now(), error=None)
            t0 = time.time()
            try:
                u.fn(run)
            except Paused:
                run.mark(u.key, status="pending", note="paused mid-unit; will resume from checkpoint")
                raise
            except Exception:
                run.mark(u.key, status="failed", error=traceback.format_exc())
                raise
            run.mark(u.key, status="done", finished=now(), seconds=round(time.time() - t0, 1))
        run.state["run"].update(status="completed", current=None, finished=now())
        run.log("run completed")
        run.save_state()
        return 0
    except Paused:
        run.state["run"].update(status="paused", current=None)
        run.log("paused (safe to restart with `run`)")
        run.save_state()
        return 0
    except KeyboardInterrupt:
        run.state["run"].update(status="interrupted", current=None)
        run.log("hard interrupt; current unit will be redone on restart")
        run.save_state()
        return 130
    except Exception as e:
        run.state["run"].update(status="failed", last_error=f"{type(e).__name__}: {e}", current=None)
        run.log(f"FAILED: {type(e).__name__}: {e}")
        run.save_state()
        return 1
    finally:
        run.pause_path.unlink(missing_ok=True)
        run.release_lock()


# ---------------------------------------------------------------- status
def run_status_label(run: Run) -> str:
    st = run.state["run"].get("status", "initialized")
    if run.is_running():
        return "PAUSE REQUESTED" if run.pause_path.exists() else "RUNNING"
    if st == "running":
        return "INTERRUPTED (process gone; `run` to resume)"
    return st.upper()


def collect_status(run: Run) -> dict:
    units = plan(run)
    stages = {}
    for s in STAGE_ORDER:
        us = [u for u in units if u.stage == s]
        if not us:
            continue
        done = [u for u in us if run.unit_done(u.key, u.outputs)]
        secs = [run.unit_state(u.key).get("seconds") for u in done if run.unit_state(u.key).get("seconds")]
        failed = [u.key for u in us if run.unit_state(u.key).get("status") == "failed"]
        stages[s] = {"done": len(done), "total": len(us), "failed": failed,
                     "mean_unit_sec": (sum(secs) / len(secs)) if secs else None}
    r = run.state["run"]
    prog = r.get("progress") if run.is_running() or r.get("current") else None
    total_u, done_u = sum(s["total"] for s in stages.values()), sum(s["done"] for s in stages.values())
    frac = 0.0
    if prog and prog.get("total") and r.get("current") == prog.get("unit"):
        frac = prog["done"] / prog["total"]
    eta, unknown = 0.0, False
    for s, v in stages.items():
        rem = v["total"] - v["done"]
        if rem and s in GATED_STAGES and not run.cfg.get("models_from") and not gate_passed(run, False):
            continue
        if rem:
            if v["mean_unit_sec"] is None:
                unknown = True
            else:
                eta += rem * v["mean_unit_sec"]
    return {"exp_id": run.exp_id, "status": run_status_label(run), "pid": r.get("pid") if run.is_running() else None,
            "started": r.get("started"), "updated": r.get("updated"), "current": r.get("current"),
            "progress": prog, "stages": stages, "units_done": done_u, "units_total": total_u,
            "percent": round(100 * (done_u + frac) / max(total_u, 1), 1), "eta_sec": eta, "eta_partial": unknown,
            "blocked": r.get("blocked"), "last_error": r.get("last_error")}


def print_status(run: Run, log_lines: int):
    s = collect_status(run)
    print(f"Experiment {s['exp_id']}: {s['status']}   {s['percent']}% ({s['units_done']}/{s['units_total']} units)")
    print(f"  started {s['started']}   last update {s['updated']}" + (f"   pid {s['pid']}" if s["pid"] else ""))
    if s["current"]:
        p = s["progress"] or {}
        extra = f"  {p.get('done')}/{p.get('total')} {p.get('detail', '')}" if p.get("unit") == s["current"] else ""
        print(f"  current: {s['current']}{extra}")
    eta = "unknown (no finished units to time yet)" if not s["eta_sec"] and s["eta_partial"] else (
        f"~{fmt_dur(s['eta_sec'])}" + ("+ (stages without timing yet not counted)" if s["eta_partial"] else ""))
    if s["units_done"] < s["units_total"]:
        print(f"  ETA (finished-unit averages): {eta}")
    if s["blocked"]:
        print(f"  BLOCKED at '{s['blocked']}': gate failed. See {run.dir / 'report.md'}; `run --force-gate` overrides.")
    if s["last_error"]:
        print(f"  last error: {s['last_error']}")
    print(f"\n  {'stage':<12}{'done/total':<12}note")
    for name, v in s["stages"].items():
        note = ("FAILED: " + ", ".join(v["failed"])) if v["failed"] else ("done" if v["done"] == v["total"] else "")
        if v["mean_unit_sec"]:
            note += f"  avg {fmt_dur(v['mean_unit_sec'])}/unit"
        print(f"  {name:<12}{v['done']}/{v['total']:<10}{note}")
    if run.log_path.exists() and log_lines:
        print(f"\n  last log lines ({run.log_path}):")
        for line in run.log_path.read_text().splitlines()[-log_lines:]:
            print("   ", line)


# ---------------------------------------------------------------- commands
def config_overrides(a) -> dict:
    extra = {}
    for kv in a.set or []:
        k, v = kv.split("=", 1)
        extra[k] = json.loads(v)
    return {"max_polygons": a.max_polygons, "rounds": a.rounds, "anchors_per_target": a.anchors_per_target,
            "targets": a.targets.split(",") if a.targets else None, "threads": a.threads, "seed": a.seed, **extra}


def add_config_args(p):
    p.add_argument("--max-polygons", type=int, help="subsample N polygons (smoke tests)")
    p.add_argument("--rounds", type=int, help="max LightGBM boosting rounds (default %d)" % DEFAULTS["rounds"])
    p.add_argument("--anchors-per-target", type=int)
    p.add_argument("--targets", help="comma list from: " + ",".join(TARGETS))
    p.add_argument("--threads", type=int)
    p.add_argument("--seed", type=int)
    p.add_argument("--set", action="append", metavar="KEY=JSON", help="extra config value, e.g. --set models_from=\"vri_hindcast_v2\"")


def cmd_run(a):
    run = Run(a.exp_id)
    ov = config_overrides(a)
    if run.exists():
        run.check_frozen(ov)
    else:
        for t in ov["targets"] or []:
            if t not in TARGETS:
                raise SystemExit(f"unknown target {t}")
        run.init(ov)
        print(f"Initialized {run.dir}")
    if run.is_running():
        raise SystemExit(f"'{a.exp_id}' is already running. Use `status`.")
    if a.background:
        cmd = [sys.executable, __file__, "run", "--exp-id", a.exp_id] + (["--force-gate"] if a.force_gate else [])
        out = open(run.dir / "stdout.log", "a")
        proc = subprocess.Popen(cmd, stdout=out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                start_new_session=True)
        if shutil.which("caffeinate"):
            subprocess.Popen(["caffeinate", "-i", "-w", str(proc.pid)], stdout=subprocess.DEVNULL,
                             stderr=subprocess.DEVNULL, start_new_session=True)
        print(f"Started in background, pid {proc.pid}. Check: python {__file__} status --exp-id {a.exp_id}")
        return 0
    return execute(run, a.force_gate)


def cmd_pause(a):
    run = Run(a.exp_id)
    if not run.exists():
        raise SystemExit("no such experiment")
    if not run.is_running():
        print("Not running.")
        return 0
    run.pause_path.write_text(now())
    print("Pause requested; the run stops at the next safe point (training saves a checkpoint first).")
    if a.wait:
        while run.is_running():
            time.sleep(2)
        print("Paused.")
    return 0


def cmd_status(a):
    run = Run(a.exp_id)
    if not run.exists():
        raise SystemExit(f"no such experiment '{a.exp_id}' (see `list`)")
    while True:
        run = Run(a.exp_id)
        if a.json:
            print(json.dumps(collect_status(run), indent=2, default=str))
        else:
            if a.watch:
                print("\033[2J\033[H", end="")
            print_status(run, a.log_lines)
        if not a.watch:
            return 0
        time.sleep(a.watch)


def cmd_reset(a):
    run = Run(a.exp_id)
    if run.is_running():
        raise SystemExit("Stop (pause) the run first.")
    if a.from_stage not in STAGE_ORDER:
        raise SystemExit(f"stage must be one of {STAGE_ORDER}")
    drop = STAGE_ORDER[STAGE_ORDER.index(a.from_stage):]
    if not a.yes:
        raise SystemExit(f"Would delete outputs and state of stages {drop}. Re-run with --yes.")
    for s in drop:
        shutil.rmtree(run.dir / s, ignore_errors=True)
        for k in [k for k in run.state["units"] if k.startswith(s + "/")]:
            del run.state["units"][k]
    (run.dir / "report.md").unlink(missing_ok=True)
    run.state["run"].update(status="initialized", blocked=None, current=None)
    run.save_state()
    run.log(f"reset from stage {a.from_stage}")
    return 0


def cmd_list(a):
    for p in sorted(RUNS_DIR.glob("*/config.json")) if RUNS_DIR.exists() else []:
        r = Run(p.parent.name)
        s = collect_status(r)
        print(f"{r.exp_id:<28}{s['status']:<18}{s['percent']}%")
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("run", "pause", "status", "reset"):
        p = sub.add_parser(name)
        p.add_argument("--exp-id", default=DEFAULT_EXP_ID)
        if name == "run":
            p.add_argument("--background", action="store_true")
            p.add_argument("--force-gate", action="store_true")
            add_config_args(p)
        elif name == "pause":
            p.add_argument("--wait", action="store_true")
        elif name == "status":
            p.add_argument("--watch", type=int, metavar="SEC")
            p.add_argument("--json", action="store_true")
            p.add_argument("--log-lines", type=int, default=5)
        else:
            p.add_argument("--from-stage", required=True)
            p.add_argument("--yes", action="store_true")
    sub.add_parser("list")
    a = ap.parse_args()
    sys.exit({"run": cmd_run, "pause": cmd_pause, "status": cmd_status, "reset": cmd_reset, "list": cmd_list}[a.cmd](a))


if __name__ == "__main__":
    main()
