#!/usr/bin/env python3
"""Wait for all 250 validated evaluations, then write the requested interpretation."""
from __future__ import annotations
import argparse
import fcntl
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from strategy_replacement_io import read, write, sha, now, require, cancelled

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "vla/runs/drawer_clearance_budget25k_20261206"
SCRIPT = ROOT / "vla/postprocess_training_budget.py"
STOP = False


def dependency_ready(run):
    status = read(run / "status.json")
    if status["status"] != "complete":
        return False, status
    require(status["evaluation"]["evaluated"] == status["evaluation"]["target"] == 250,
            "Completed pipeline lacks 250 evaluations")
    require(status["training"]["status"] == "complete" and status["training"]["step"] == 25000,
            "Default training has not completed")
    require(read(run / "stages/analysis.json")["status"] == "PASS", "Base analysis has not passed")
    comparison = read(run / "analysis/comparison.json")
    require(comparison["status"] == "complete" and comparison["combined"]["episodes"] == 250,
            "Incomplete comparison")
    receipts = comparison["validation"]
    require(len(receipts) == 10 and {r["task"] for r in receipts} == {f"T{i}" for i in range(1, 11)}
            and all(r["status"] == "PASS" and r["episodes"] == 25 for r in receipts),
            "Not all task evaluations are validated")
    require((run / "analysis/report.html").is_file(), "Base report missing")
    return True, status


def verify_request(request):
    for field in ("source_sha256", "input_sha256"):
        for path, expected in request[field].items():
            require(sha(path) == expected, f"Follow-up input/source changed: {path}")


def interrupted(signum, frame):
    global STOP
    STOP = True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=RUN)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    run = args.run.resolve()
    require(run == RUN, "Unexpected experiment")
    folder = run / "analysis/interpretation_followup"
    request = read(folder / "request.json")
    require(request["run"] == str(run), "Follow-up ownership mismatch")
    verify_request(request)
    if args.check_only:
        ready, dependency = dependency_ready(run)
        print({"source_input_check": "PASS", "ready": ready, "dependency_stage": dependency["stage"]})
        return
    child = None
    acquired = False
    def update(state, **fields):
        write(folder / "status.json", dict(status=state, updated_at=now(), pid=os.getpid(),
                                          request_sha256=sha(folder / "request.json"), **fields))
    with (folder / "wait.lock").open("a+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            acquired = True
            while True:
                if STOP:
                    raise KeyboardInterrupt("Follow-up paused")
                cancelled(run)
                ready, dependency = dependency_ready(run)
                if ready:
                    break
                update("waiting_for_evaluation", dependency_status=dependency["status"],
                       dependency_stage=dependency["stage"],
                       evaluated=dependency["evaluation"]["evaluated"], target=250)
                time.sleep(15)
            verify_request(request)
            command = [sys.executable, str(SCRIPT), "--run", str(run)]
            with (folder / "postprocess.log").open("a") as log:
                child = subprocess.Popen(command, cwd=ROOT, stdin=subprocess.DEVNULL,
                                         stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                update("writing_interpretation", child_pid=child.pid, command=command)
                while child.poll() is None:
                    if STOP:
                        raise KeyboardInterrupt("Follow-up paused")
                    cancelled(run)
                    time.sleep(2)
                require(child.returncode == 0, f"Interpretation failed ({child.returncode}); see postprocess.log")
            verify_request(request)
            outputs = [run / "analysis/interpretation.json", run / "analysis/report_with_interpretation.html"]
            require(all(p.is_file() for p in outputs), "Interpretation output missing")
            update("complete", finished_at=now(), report=str(outputs[1]),
                   output_sha256={str(p): sha(p) for p in outputs},
                   comparison_sha256=sha(run / "analysis/comparison.json"))
        except BaseException as error:
            if acquired:
                update("interrupted" if isinstance(error, KeyboardInterrupt) else "failed", error=repr(error))
            raise
        finally:
            if child is not None and child.poll() is None:
                child.terminate()
                try:
                    child.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait(timeout=10)


if __name__ == "__main__":
    signal.signal(signal.SIGINT, interrupted)
    signal.signal(signal.SIGTERM, interrupted)
    main()
