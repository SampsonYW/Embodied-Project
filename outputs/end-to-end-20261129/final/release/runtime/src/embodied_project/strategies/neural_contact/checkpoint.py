"""Choose the control interface recorded in a neural contact checkpoint."""
import torch


def policy_module(path):
    from . import local_policy, model, policy

    metadata = torch.load(path, map_location="cpu", weights_only=True)
    action_format = metadata.get("format")
    if action_format == local_policy.FORMAT:
        return local_policy
    if action_format == model.FORMAT:
        return policy
    from embodied_project.strategies.metric_contact import FORMAT
    if action_format == FORMAT:
        from embodied_project.strategies.metric_contact import policy as metric_policy
        return metric_policy
    raise ValueError(f"Unknown neural contact action format: {action_format!r}")
