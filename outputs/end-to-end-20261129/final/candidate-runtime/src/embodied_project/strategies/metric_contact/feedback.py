"""Stage-control settings shared by the metric BC, SAC and deployment factories."""

FEATURES = ("adaptive_hover", "guarded_stages", "verify_grasp", "verify_release", "recenter_stack", "overlap_handoff", "verify_sort_grasp", "clear_release_v1")
PARAMETER = {"type": "object", "label": "阶段反馈控制", "description": "按任务选择接近高度、验抓、松爪控制、放后复核或双臂交接"}
RETRY_PARAMETER = {"label": "验抓规则 SHA-256"}


def settings(task, requested, *, precision=False):
    if requested is None:
        return {}
    if isinstance(requested, (list, tuple)):
        requested = dict.fromkeys(requested, True)
    if not isinstance(requested, dict) or any(type(value) is not bool for value in requested.values()):
        raise ValueError("Stage feedback must specify boolean features")
    allowed = {"adaptive_hover", "guarded_stages"}
    if task in ("lift", "stack"):
        allowed.add("verify_grasp")
    if task == "sort":
        allowed.update(("overlap_handoff", "verify_sort_grasp"))
    if task == "stack" and precision:
        allowed.update(("verify_release", "recenter_stack", "clear_release_v1"))
    if requested.keys() - allowed:
        raise ValueError(f"Unsupported {task} stage feedback: {sorted(requested.keys() - allowed)}")
    if task == "stack" and requested.get("guarded_stages") and requested.get("verify_grasp"):
        raise ValueError("Guarded Stack already owns the grasp check and retry")
    return {name: True for name in FEATURES if requested.get(name)}


def retry_fingerprint(feedback, pinned=None):
    if isinstance(feedback,dict):
        enabled=feedback.get("verify_grasp",False)
    else:
        enabled="verify_grasp" in (feedback or ())
    if not enabled:
        if pinned is not None:
            raise ValueError("A retry-monitor fingerprint requires verify_grasp")
        return None
    from embodied_project.strategies.metric_retry import visual_lift
    if pinned is None:
        return visual_lift.fingerprint()
    visual_lift.evidence_for(pinned)
    return pinned


def recorded_retry_fingerprint(record):
    """An unversioned historical actor remains readable; never infer an old rollout's rule."""
    active = record.get("feedback") or {}
    pinned = record.get("retry_monitor_sha256")
    if pinned is not None:
        return retry_fingerprint(active, pinned)
    if "visual_rule" not in record or not retry_fingerprint(active):
        return None
    from embodied_project.strategies.metric_retry import visual_lift
    for legacy in (False, True):
        if record["visual_rule"] == visual_lift.contract(legacy=legacy):
            return visual_lift.fingerprint(legacy=legacy)
    raise ValueError("Unrecognized historical grasp-monitor definition")


def same_recorded_controls(policy, demonstrations):
    active=policy.get("feedback") or {}
    if active!=(demonstrations.get("feedback") or {}):
        return False
    policy_pin=recorded_retry_fingerprint(policy)
    demo_pin=recorded_retry_fingerprint(demonstrations)
    return policy_pin==demo_pin and (not active.get("verify_grasp") or policy_pin is not None)


def control_fields(task, record, requested=None, *, precision=False, retry_monitor_sha256=None):
    """Resolve a new rollout and retain its exact recipe when a publisher supplied it."""
    saved = recorded_retry_fingerprint(record)
    active = settings(task, record.get("feedback") if requested is None else requested, precision=precision)
    pinned = retry_monitor_sha256
    if active.get("verify_grasp"):
        if saved is not None and requested is None and pinned not in (None, saved):
            raise ValueError("The requested retry rule differs from the saved policy")
        if requested is None and saved is None and pinned is None:
            raise ValueError("Unversioned historical verify_grasp. Explicitly select its feedback to pin a fresh rollout.")
        pinned = pinned or saved
    resolved = retry_fingerprint(active, pinned)
    result = {"feedback": active}
    if resolved is not None:
        result["retry_monitor_sha256"] = resolved
    return result


def apply(policy, task, root, feedback, *, precision=False, retry_monitor_sha256=None):
    active = settings(task, feedback, precision=precision)
    rule = retry_fingerprint(active, retry_monitor_sha256)
    if not active:
        return policy
    policy.planner.adapt_hover = active.get("adaptive_hover", False)
    guarded = active.get("guarded_stages", False)
    policy.planner.guarded_stages = guarded
    if task == "sort":
        policy.planner.fast_handoff = active.get("overlap_handoff", False)
    if (task == "sort" and active.get("verify_sort_grasp")) or (task == "stack" and guarded):
        from .sort_control import PickupGuard
        contact = policy.prefix if precision else policy
        contact.pickup_guard = PickupGuard(task)
        contact.last_motion_phase = None
    if precision:
        policy.verify_placement = active.get("verify_release", False)
        policy.recenter_after_release = active.get("recenter_stack", False)
        if active.get("clear_release_v1"):
            from embodied_project.strategies.metric_stack.release_clearance import ClearanceRelease
            policy.clear_release = ClearanceRelease()
        else:
            policy.clear_release = None
        if guarded:
            from embodied_project.strategies.metric_retry.policy import reserve_steps
            policy.planner.retry_reserve = reserve_steps(policy.planner, task, precision=True)
    if active.get("verify_grasp"):
        from embodied_project.strategies.metric_retry.policy import attach_monitor
        return attach_monitor(policy, root=root, task=task, mode="visual_lift", sha256=rule)
    return policy


def diagnostics(policy):
    report = policy.diagnostics
    fields = ("hover_adjustments", "transit_ik_reseeds", "rejection_phase", "retry_issued", "retry_monitor", "release_verification", "release_clearance", "post_placement",
              "sort_handoff", "sort_handoff_saved_steps", "sort_grasp", "stack_grasp", "target_acquisition",
              "control_failure", "placement_guard")
    return {field: report[field] for field in fields if field in report}


def cli(parser):
    parser.add_argument("--feedback", choices=FEATURES, nargs="*",
                        help="Stage controls for this rollout. Pass an empty list for the original controller.")
    parser.add_argument("--retry-monitor-sha256",help="Pin the visual rule used for verify_grasp across this rollout.")
