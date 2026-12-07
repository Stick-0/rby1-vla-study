"""CPU-only regression of T7 geometry-cache ordering and route preservation."""
from __future__ import annotations
import ast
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
import oracle_strategy_drawer_v3 as v3
from oracle_strategy_drawer import DrawerStrategyOracle as FrozenV1
from oracle_strategy_drawer_v2 import DrawerStrategyOracle as FrozenV2

EXPECTED_V1_SHA = "dfc20c687184d2e5f987e2c46773753b1a276449f0a4f349aa02ec76aebaae84"
EXPECTED_V2_SHA = "e19590509574923a34794934ea3b3435c589a2bb97128340fd76c5657b1ca81c"
BODY_PATH = "/World/Scene/Drawer001"
COLLIDER_PATH = BODY_PATH+"/Collisions/Collider1_m"


def rejects(function):
    try:
        function()
    except ValueError:
        return
    raise AssertionError("Invalid input was accepted")


def cache_fixture(task="T7"):
    """Execute the exact original lazy-cache methods with a translated USD mock.

The mock only replaces USD/physics I/O. The original method AST, path-keyed
cache, initial-body transform and later live-body transform execute unchanged.
"""
    tree = ast.parse((SCRIPTS / "sim_env.py").read_text())
    task_class = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "TaskEnv")
    names = {"_mesh_points_local", "_link_points_robot", "handle_point", "link_box"}
    methods = [copy.deepcopy(node) for node in task_class.body if isinstance(node, ast.FunctionDef) and node.name in names]
    cls = ast.ClassDef(name="CacheProbe", bases=[], keywords=[], body=methods, decorator_list=[])
    program = ast.fix_missing_locations(ast.Module(body=[cls], type_ignores=[]))
    mesh_marker = object(); collision_marker = object()
    env_holder = {}
    vertices = np.array([[x, y, z] for x in (0., .022) for y in (-.05, .05) for z in (0., .024)])
    class Mesh:
        def IsA(self, marker): return marker is mesh_marker
        def HasAPI(self, marker): return marker is collision_marker
        def GetPointsAttr(self): return SimpleNamespace(Get=lambda: vertices.copy())
        def ComputeLocalToWorldTransform(self, _):
            M = np.eye(4); M[:3, 3] = env_holder["env"].world_position()
            return M.T
    mesh = Mesh()
    class RootPrim:
        pass
    namespace = dict(np=np,
        Usd=SimpleNamespace(PrimRange=lambda prim: [mesh], TimeCode=SimpleNamespace(Default=lambda: None)),
        UsdGeom=SimpleNamespace(Mesh=lambda prim: prim, Xformable=lambda prim: prim),
        UsdPhysics=SimpleNamespace(CollisionAPI=collision_marker),
        quat_to_mat=lambda q: np.eye(3), rot_z=lambda yaw: np.eye(3))
    # IsA receives the callable itself in real USD, so use that same identity.
    mesh_marker = namespace["UsdGeom"].Mesh
    exec(compile(program, "<original TaskEnv cache methods>", "exec"), namespace)
    env = namespace["CacheProbe"]()
    env.task = task; env.travel = 0.; env.base = np.zeros(3); env.yaw = 0.
    env.closed_position = np.array([.6, .18, .98])
    env.world_position = lambda: env.closed_position-np.array([env.travel, 0., 0.])
    body = SimpleNamespace(prim_path=BODY_PATH, get_world_pose=lambda: (env.world_position(), np.array([1., 0., 0., 0.])))
    env.stage = SimpleNamespace(GetPrimAtPath=lambda path: RootPrim())
    env.success = SimpleNamespace(bodies={"drawer": [body]}, initial_bodies={"drawer": [((env.closed_position.copy(), np.array([1., 0., 0., 0.])), None, None)]})
    env._fixture_body = lambda suffix: ("drawer", body)
    env.drawer_travel = lambda suffix: env.travel
    env_holder["env"] = env
    return env


def constructor_probe(task):
    env = cache_fixture(task); events = []
    original_handle = env.handle_point
    def handle(suffix):
        events.append("handle")
        return original_handle(suffix)
    env.handle_point = handle
    env.model = SimpleNamespace(q_from_dict=lambda values: np.zeros(7))
    env.names = []; env.get_q = lambda: []
    def parent_init(self, given):
        events.append("parent_init")
        assert (BODY_PATH in getattr(given, "_mesh_cache", {})) == (task == "T7")
        self.env = given; self.side = "right"; self.target_p = np.zeros(3); self.target_R = np.eye(3)
        self.notes = {}; self.kinematic_report = {}
    with patch.object(FrozenV2, "__init__", parent_init), patch.object(FrozenV2, "metadata", return_value={}), \
            patch.object(v3, "plan_kinematic_corridor", return_value=(np.zeros(7), {"status": "PASS"})):
        obj = v3.DrawerStrategyOracle(env)
    assert events == (["handle", "parent_init"] if task == "T7" else ["parent_init"])
    return obj


def route_calls(function):
    calls = []
    obj = v3.DrawerStrategyOracle.__new__(v3.DrawerStrategyOracle)
    obj.env = SimpleNamespace(task="T7", target=np.zeros(7), arms={"right": np.arange(7)})
    obj.side = "right"; obj.target_p = np.array([.55, .165, 1.015]); obj.target_R = np.eye(3)
    obj.approach_arm_goal = np.zeros(7)
    obj.original = SimpleNamespace(T7_CLEAR=np.array([.3, .45, 1.1]), FPS=15, smooth=lambda t: t*t*(3-2*t))
    o = SimpleNamespace(active={}, joint_goal={}, desired={"right": (obj.target_p.copy(), np.eye(3))})
    def move(side, p, R=None, **kwargs):
        calls.append(dict(kind="move", side=side, p=np.asarray(p).tolist(), R=None if R is None else np.asarray(R).tolist(), kwargs=kwargs))
        o.desired[side] = (np.asarray(p).copy(), np.eye(3) if R is None else R.copy())
        yield
    def grip(side, closed, seconds, **kwargs):
        calls.append(dict(kind="grip", side=side, closed=closed, seconds=seconds, kwargs=kwargs)); yield
    def wait(seconds):
        calls.append(dict(kind="wait", seconds=seconds)); yield
    o.move = move; o.grip = grip; o.wait = wait
    o.pose_at = lambda side, q: (obj.target_p+np.array([0., 0., .065]), np.eye(3))
    obj._oracle = o
    obj._aligned_sweep_gate = lambda: calls.append(dict(kind="gate", name="aligned"))
    obj._insertion_gate = lambda: calls.append(dict(kind="gate", name="insertion"))
    obj._pull_gate = lambda: calls.append(dict(kind="gate", name="pull"))
    list(function(obj))
    return calls


def run_checks():
    checks = []
    actual_hashes = {name: hashlib.sha256((SCRIPTS / name).read_bytes()).hexdigest() for name in ("oracle_strategy_drawer.py", "oracle_strategy_drawer_v2.py")}
    assert actual_hashes["oracle_strategy_drawer.py"] == EXPECTED_V1_SHA
    assert actual_hashes["oracle_strategy_drawer_v2.py"] == EXPECTED_V2_SHA
    checks.append("frozen_v1_v2_source_hashes_unchanged")
    env = cache_fixture(); closed = env.handle_point("Drawer001")
    assert BODY_PATH in env._mesh_cache
    env.travel = .21698620915412903
    assert np.allclose(env.handle_point("Drawer001")+[env.travel, 0, 0], closed, atol=1e-12)
    checks.append("original_cache_methods_warmed_closed_apply_translation_once")
    late = cache_fixture(); late._mesh_points_local("drawer", 0, COLLIDER_PATH)
    assert COLLIDER_PATH in late._mesh_cache and BODY_PATH not in late._mesh_cache
    late.travel = env.travel
    error = np.linalg.norm(late.handle_point("Drawer001")+[late.travel, 0, 0]-closed)
    assert np.isclose(error, late.travel, atol=1e-12)
    checks.append("separate_collider_key_does_not_warm_root_late_cache_reproduces_double_travel")
    obj = constructor_probe("T7")
    checks.append("v3_warms_body_root_before_frozen_parent_initialization")
    constructor_probe("T4")
    checks.append("T4_constructor_avoids_T7_cache_or_replanning")
    bad = cache_fixture(); bad.travel = .02
    with patch.object(FrozenV2, "__init__", side_effect=AssertionError("parent must not run")):
        rejects(lambda: v3.DrawerStrategyOracle(bad))
    checks.append("already_open_drawer_rejected_before_parent_init")
    with patch.object(FrozenV2, "observe", return_value={}):
        obj.env.travel = .2
        result = obj.observe()
        assert result["handle_translation_identity_error_m"] < 1e-12
        correct_handle = obj.env.handle_point
        obj.env.handle_point = lambda suffix: correct_handle(suffix)-np.array([.2, 0, 0])
        rejects(obj.observe)
    checks.append("live_translation_identity_passes_correct_and_rejects_double_shift")
    obj4 = v3.DrawerStrategyOracle.__new__(v3.DrawerStrategyOracle); obj4.env = SimpleNamespace(task="T4")
    with patch.object(FrozenV2, "_drawer_plan", return_value=iter(["original_T4"])) as parent:
        assert list(obj4._drawer_plan()) == ["original_T4"] and parent.call_count == 1
    checks.append("T4_route_delegates_to_frozen_parent")
    old, new = route_calls(FrozenV1._drawer_plan), route_calls(v3.DrawerStrategyOracle._drawer_plan)
    assert len(old) == len(new)
    differences = []
    for a, b in zip(old, new):
        if a != b:
            assert a["kind"] == b["kind"] == "move"
            assert a["kwargs"] == b["kwargs"] and a["side"] == b["side"] and a["R"] == b["R"]
            assert a["kwargs"]["stage"] in ("drawer:single_finger_pull", "drawer:vertical_withdraw_open")
            assert np.allclose(np.asarray(b["p"])-a["p"], [.025, 0., 0.])
            differences.append(a["kwargs"]["stage"])
    assert differences == ["drawer:single_finger_pull", "drawer:vertical_withdraw_open"]
    checks.append("T7_all_speeds_grips_gates_preserved_only_pull_and_following_withdraw_x_shift25mm")
    for name in ("_plan", "_aligned_sweep_gate", "_insertion_gate", "_pull_gate", "step"):
        assert getattr(v3.DrawerStrategyOracle, name) is getattr(FrozenV2, name)
    checks.append("original_bowl_plan_and_method_gates_inherited_unchanged")
    return dict(status="PASS", count=len(checks), checks=checks, source_sha256=actual_hashes,
                late_cache_error_m=float(error), expected_recorded_drawer_travel_m=env.travel,
                limitation="CPU ordering/transform/route regression only; new physical pilot remains required.")


if __name__ == "__main__":
    print(json.dumps(run_checks(), ensure_ascii=False, indent=2))
