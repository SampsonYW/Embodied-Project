from types import SimpleNamespace

from embodied_project.strategies.metric_contact import sort_control


class Check:
    wants_frame = staticmethod(lambda tick, duration: tick % 2 == 0 or tick >= duration-1)
    def __init__(self, arm):
        self.diagnostics = {"arm":arm}

    def observe(self, sensor, obs, tick, duration):
        self.diagnostics["tick"] = tick
        return obs["verdict"]


def planner(phase, calls, result):
    def miss(arm, remaining_steps):
        calls.append((arm, remaining_steps))
        return result
    return SimpleNamespace(motion_phase=phase, handle_grasp_miss=miss)


def test_sort_waits_for_confirmation_without_advancing_transfer_or_recurrent_actions(monkeypatch):
    monkeypatch.setattr(sort_control, "SortGraspCheck", Check)
    guard = sort_control.SortPickup()
    calls = []
    plan = planner(("right",3,25,26),calls,"retry")
    for _ in range(guard.grace):
        assert guard.advance(plan,None,{"verdict":"uncertain"})
    assert not guard.advance(plan,None,{"verdict":"uncertain"})
    assert calls == [("right",guard.horizon-guard.grace)]
    right = guard.report["right"]
    assert right["retries"] == 1 and right["attempts"][-1]["next"]=="retry"
    assert right["latest"]["tick"]==25+guard.grace


def test_sort_records_success_only_after_carried_evidence_and_separates_arms(monkeypatch):
    monkeypatch.setattr(sort_control, "SortGraspCheck", Check)
    guard = sort_control.SortPickup()
    calls = []
    plan = planner(("right",3,7,26),calls,"retry")
    assert not guard.advance(plan,None,{"verdict":"miss"})
    plan.motion_phase = ("right",3,14,15)
    assert not guard.advance(plan,None,{"verdict":"carried"})
    plan.motion_phase = ("left",3,25,26)
    assert not guard.advance(plan,None,{"verdict":"carried"})
    assert calls == [("right",400)]
    assert [a["next"] for a in guard.report["right"]["attempts"]] == ["retry","transport"]
    assert guard.report["left"]["attempts"][0]["next"] == "transport"
    assert guard.cameras(("left",3,0,26)) == ("front","left_wrist")
    guard.reset()
    assert not guard.report and not guard.clock
