"""State-feedback expert: keep one physical scene and retry incomplete skills."""
import json

from oracle import Oracle
from oracle_recovery_pickplace import PLANS as PICK_PLANS, RecoveryUnreachable
from oracle_recovery_articulated import PLANS as FIXTURE_PLANS

PLANS = {**PICK_PLANS, **FIXTURE_PLANS}


class RecoveryOracle(Oracle):
    def __init__(self, env, max_skill_attempts=8, event_sink=None):
        super().__init__(env)
        self.max_skill_attempts = max_skill_attempts
        self.recovery_options = {"max_attempts": max_skill_attempts}
        self.recovery_counts = {}
        self.frame_index = 0
        self.events = []
        self.event_sink = event_sink
        self.plan = self._run()

    def event(self, name, **fields):
        if name in {"drawer_open_attempt", "drawer_close_attempt", "knob_attempt"}:
            key = name.removesuffix("_attempt") + ":" + fields.get("body", "fixture")
            self.recovery_counts[key] = self.recovery_counts.get(key, 0) + 1
        row = {"event": name, "frame": self.frame_index,
               "sim_time": float(self.env.time), "stage": self.stage, **fields}
        row = json.loads(json.dumps(row, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x)))
        self.events.append(row)
        if self.event_sink:
            self.event_sink(row)

    def _run(self):
        for cycle in range(1, self.max_skill_attempts + 1):
            self.event("plan_start", cycle=cycle)
            yield from PLANS[self.task](self)
            # The task evaluator updates exactly once per control step in the collector.
            # Never reset its latch or the scene during recovery.
            self.stage = "completion_check"
            yield from self.wait(4.0)
            if self.env.success.raw_predicate:
                self.event("task_conditions_met", cycle=cycle)
                while self.env.success.raw_predicate:
                    yield
            self.event("plan_retry", cycle=cycle, reason="final_predicate_false")
        raise RecoveryUnreachable("Task still incomplete after full-plan recovery cycles")
