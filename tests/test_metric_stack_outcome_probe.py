import numpy as np
from unittest.mock import Mock

from embodied_project.strategies.metric_stack import outcome_probe as probe
from embodied_project.strategies.metric_stack import policy


def test_deployed_pulse_only_reads_actor_features_and_keeps_bc_release():
    window = np.zeros((4, 48), dtype=np.float32)
    window[-1, :3] = [.5, -.2, .1]
    bc = np.array([.08, .2, -.4, .63], dtype=np.float32)
    forbidden = Mock(side_effect=AssertionError("Simulation truth reached deployed control"))
    visual = probe.select_action("visual", 0, 4, bc, window, forbidden)
    np.testing.assert_allclose(visual[:3], policy.alignment_action([.01, -.004], .002)[:3], rtol=1e-6)
    assert visual[3] == bc[3]
    oracle = lambda: window[-1, :3] * .02
    np.testing.assert_array_equal(probe.select_action("oracle", 0, 4, bc, window, oracle), visual)
    reverse = probe.select_action("reverse_oracle", 0, 4, bc, window, oracle)
    np.testing.assert_array_equal(reverse[:3], -visual[:3])
    assert reverse[3] == bc[3]
    for name in probe.METHODS:
        assert probe.select_action(name, 4, 4, bc, window, forbidden) is bc
    assert probe.select_action("bc", 1, 4, bc, window, forbidden) is bc
    forbidden.assert_not_called()


def test_audit_accepts_identical_nonentry_and_checks_terminal_state_and_noise():
    pose = np.stack([np.eye(4), np.eye(4)])
    snapshot = dict(q=[0.] * 6, poses=pose.tolist(), velocities=np.zeros((2,6)).tolist())
    original = dict(commands=[np.zeros(6)], applied=[np.zeros(6)], snapshot=None, qvel=None,
                    terminal=snapshot, noise=[b"observed"])
    case = dict(sha256="same-condition", joints=np.zeros((2,6)), cubes=pose)
    audit = probe.audit_pair(case, case, original, original)
    assert audit["matched"] and audit["terminal_without_entry"]["matched"]
    changed = pose.copy()
    changed[0, 0, 3] = .001
    different = dict(original, terminal=dict(snapshot, poses=changed.tolist()))
    assert not probe.audit_pair(case, case, original, different)["matched"]
    assert not probe.audit_pair(case, case, original, dict(original, noise=[b"other"]))["matched"]
    assert not probe.audit_pair(case, case, original, dict(original, snapshot=snapshot, qvel=np.zeros(6)))["matched"]


def test_course_and_paired_counts_keep_nonentry_and_exclude_unmatched_contrasts():
    layouts = []
    for seed, entered, base, other, matched in (
            (3, False, False, False, True), (4, True, True, False, True),
            (5, True, False, True, True), (6, True, False, True, False)):
        def branch(success, valid):
            return dict(success=success, entered=entered, true_after_pulse_m=[.004, 0, 0] if entered else None,
                        audit={"matched": valid})
        branches = {name: branch(other, matched) for name in probe.METHODS}
        branches["bc"] = branch(base, True)
        layouts.append(dict(seed=seed, branches=branches))
    result = probe.summarize(layouts)["visual"]
    assert (result["layouts"], result["matched"], result["entered"]) == (4, 3, 2)
    assert (result["successes"], result["matched_successes"]) == (2, 1)
    assert (result["gained"], result["lost"], result["unmatched"]) == ([5], [4], [6])
