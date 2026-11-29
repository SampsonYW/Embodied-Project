"""Construct the exact frozen grasp prefix for Stack demonstrations."""


import embodied_project.controllers.stage_feedback as stage_control


def prefix_feedback(feedback):
    active = stage_control.settings("stack",feedback,precision=True)
    return {k:v for k,v in active.items() if k in ("adaptive_hover","guarded_stages","verify_grasp")}


def original_policy(fine, root, feedback, retry_monitor_sha256=None):
    # The fine wrapper owns its grasp monitor. Its raw prefix has the same weights but no monitor.
    active = prefix_feedback(feedback)
    pin = retry_monitor_sha256 or (getattr(fine,"monitor_sha256",None) if active.get("verify_grasp") else None)
    return stage_control.apply(fine.prefix,"stack",root,active,retry_monitor_sha256=pin)
