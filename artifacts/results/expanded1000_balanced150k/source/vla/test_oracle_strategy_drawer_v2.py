"""CPU regression against recorded T4 physics; no simulator or GPU launch."""
from __future__ import annotations
import copy
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "lightwheel_rby1_transfer/vla_lab/scripts"
sys.path.insert(0, str(SCRIPTS))
from oracle_strategy_drawer import DrawerStrategyOracle as FrozenOracle, StrategyRejected
from oracle_strategy_drawer_v2 import DrawerStrategyOracle, measure_open_gripper, MEASUREMENT_REVISION

TRACE_ROOT = ROOT / "vla/runs/grasp_strategy_replacement_20261203/preflight_oracles/T4/episodes"


def rejects(function, exception=ValueError):
    try:
        function()
    except exception:
        return
    raise AssertionError("Invalid measurement/gate unexpectedly accepted")


def regression(trace, attempt):
    """Exercise inherited observe/insertion/pull/report using real measured rows."""
    obj = DrawerStrategyOracle.__new__(DrawerStrategyOracle)
    obj.env = SimpleNamespace(task="T4", grip_open={"right": True})
    obj._oracle = SimpleNamespace(stage="initial")
    obj.side = "right"; obj.selected_finger = "ee_finger_r2"; obj.other_finger = "ee_finger_r1"
    obj._v2_max_inward_closure = np.zeros(2); obj._v2_max_outward_deflection = np.zeros(2)
    obj._v2_min_outward_position = None; obj._v2_command_closed_frames = 0; obj._v2_measured_frames = 0
    obj._pending_contacts = {}; obj._contact_counts = {}; obj._contact_max = {}
    obj._open_violations = 0; obj._max_axis = 0.; obj._max_insert_xy = 0.; obj._max_insert_drawer = 0.
    obj.samples = []; obj.failure_reason = None; obj.insert_verified = False; obj.pull_verified = False
    parameters = attempt["strategy_report"]["parameters"]
    obj.target_p = np.array(parameters["target_tcp"]); obj.target_R = np.array(parameters["target_rotation"])
    obj.initial_geometry = SimpleNamespace(as_dict=lambda: parameters["geometry"])
    obj.kinematic_report = parameters["kinematic_precheck"]
    first_insert = next(i for i, row in enumerate(trace) if row["post_apply"]["phase"] == "insert")
    before = trace[first_insert-1]["post_apply"]
    obj._insert_start = dict(tcp=np.array(before["tcp"]), travel=before["drawer_travel_m"])
    for index, row in enumerate(trace):
        recorded = row["post_apply"]
        if recorded["phase"] == "rejected":
            continue
        obj.phase = recorded["phase"]; obj._oracle.stage = recorded["stage"]
        obj._pending_contacts = dict(recorded["drawer_contact_impulses_ns"])
        with patch.object(FrozenOracle, "_measurement", return_value=(copy.deepcopy(recorded), None)):
            measured = obj.observe()
            if recorded["phase"] == "insert_settle" and trace[index+1]["post_apply"]["phase"] == "pull":
                obj._insertion_gate()
            if recorded["phase"] == "pull_settle" and trace[index+1]["post_apply"]["phase"] == "rejected":
                obj._pull_gate()
    report = obj.strategy_report()
    assert obj.insert_verified and obj.pull_verified and report["passed"]
    assert report["metrics"]["gripper_open_violations"] == 0
    assert report["metrics"]["command_closed_frames"] == 0
    assert report["measurement_revision"] == MEASUREMENT_REVISION
    assert report["parameters"]["measurement_revision"] == MEASUREMENT_REVISION
    json.dumps(report, allow_nan=False)
    # Real motion/contact gates are inherited and still reject corrupted evidence.
    last = trace[-2]["post_apply"]
    with patch.object(FrozenOracle, "_measurement", return_value=(copy.deepcopy(last), None)):
        obj._contact_counts["pull:ee_finger_r1"] = 1
        rejects(obj._pull_gate, StrategyRejected)
        del obj._contact_counts["pull:ee_finger_r1"]
        obj._max_axis = 11.
        rejects(obj._pull_gate, StrategyRejected)
    return report


def run_checks():
    checks = []
    assert measure_open_gripper([-.045, .045], True)["fingers_open"]
    checks.append("nominal_open_passes")
    assert measure_open_gripper([-.04524, .04828], True)["fingers_open"]
    checks.append("recorded_outward_deflection_is_not_inward_closing")
    assert not measure_open_gripper([-.045, .045], False)["fingers_open"]
    checks.append("closed_command_rejected_even_with_open_measured_joints")
    for q in ([-.0434, .045], [-.045, .0434], [0., 0.]):
        assert not measure_open_gripper(q, True)["fingers_open"]
    checks.append("either_inward_finger_or_closed_pair_rejected")
    assert measure_open_gripper([-.0435, .0435], True)["fingers_open"]
    checks.append("original_1p5mm_inward_tolerance_boundary_preserved")
    for q in ([np.nan, .045], [-.045, np.inf], [-np.inf, .045], [.045], [[-.045, .045]]):
        rejects(lambda q=q: measure_open_gripper(q, True))
    checks.append("nonfinite_and_wrong_shape_measurements_rejected")
    rejects(lambda: measure_open_gripper([-.045, .045], 1))
    checks.append("nonboolean_command_rejected")
    for name in ("_drawer_plan", "_plan", "_aligned_sweep_gate", "_insertion_gate", "_pull_gate", "step"):
        assert getattr(DrawerStrategyOracle, name) is getattr(FrozenOracle, name)
    checks.append("motion_geometry_contact_axis_gates_inherited_without_override")
    directories = sorted(TRACE_ROOT.glob("seed*"))
    assert len(directories) == 15
    results = []
    for directory in directories:
        trace = [json.loads(line) for line in (directory / "strategy_trace.jsonl").read_text().splitlines()]
        attempt = json.loads((directory / "attempt.json").read_text())
        report = regression(trace, attempt)
        results.append(dict(seed=attempt["seed"], recorded_old_open_violations=attempt["strategy_report"]["metrics"]["gripper_open_violations"],
            new_open_violations=report["metrics"]["gripper_open_violations"],
            maximum_finger_outward_deflection_m=report["metrics"]["maximum_finger_outward_deflection_m"],
            maximum_finger_inward_closure_m=report["metrics"]["maximum_finger_inward_closure_m"],
            method_evidence_passed=report["passed"], official_success_reinterpreted=False))
    checks += ["all_15_recorded_physics_traces_pass_directional_open_and_existing_method_gates",
               "inherited_pull_gate_still_rejects_other_finger_contact",
               "inherited_pull_gate_still_rejects_nonvertical_axis",
               "metadata_and_report_revision_and_diagnostics_are_json_native"]
    return dict(status="PASS", count=len(checks), checks=checks, recorded_regression=results,
        frozen_original_sha256=hashlib.sha256((SCRIPTS / "oracle_strategy_drawer.py").read_bytes()).hexdigest(),
        limitation="Recorded method evidence only; earlier attempts remain failed, and new live withdrawal/retreat plus official success must still be verified.")


if __name__ == "__main__":
    print(json.dumps(run_checks(), ensure_ascii=False, indent=2))
