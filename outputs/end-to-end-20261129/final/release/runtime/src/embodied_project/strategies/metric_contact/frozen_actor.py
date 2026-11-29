"""Publish and verify a frozen metric actor together with its evaluated stage controls."""

from pathlib import Path
from shutil import copyfile
from tempfile import NamedTemporaryFile

import torch

from embodied_project.policy.artifacts import digest
from embodied_project.strategies.neural_contact.sac import actor_hash
from . import FORMAT, feedback as stage_control


def shared_retry_pin(feedback, reference, protocols, explicit=None, *, explicit_feedback=False):
    if explicit is not None or not feedback.get("verify_grasp"):
        return stage_control.retry_fingerprint(feedback,explicit)
    enabled = [r for r in protocols if (r.get("feedback") or {}).get("verify_grasp")]
    known = {stage_control.recorded_retry_fingerprint(r) for r in enabled}
    if None in known and not explicit_feedback:
        raise ValueError("An earlier run enabled verify_grasp without recording its rule. Set --feedback for a fresh comparison.")
    known.discard(None)
    if len(known)>1:
        raise ValueError("Candidate grasp monitors differ; specify one common --retry-monitor-sha256")
    preferred = next(iter(known)) if known else stage_control.recorded_retry_fingerprint(reference)
    if not preferred and not explicit_feedback and (reference.get("feedback") or {}).get("verify_grasp"):
        raise ValueError("The reference actor has an unversioned grasp monitor. Explicitly set --feedback for a fresh comparison.")
    return stage_control.retry_fingerprint(feedback,preferred)


def freeze_actor(record, destination, feedback, retry_monitor_sha256=None):
    """Copy unchanged artifacts byte-for-byte. A different recipe changes only deployment metadata."""
    from . import policy as coarse
    from embodied_project.strategies.metric_stack import policy as precision

    source, destination = Path(record["path"]), Path(destination)
    if source.resolve() == destination.resolve():
        raise ValueError("A selected actor must be published separately from the ranked source")
    with NamedTemporaryFile(dir=destination.parent,suffix=".pt.part",delete=False) as stream:
        temporary = Path(stream.name)
    try:
        copyfile(source,temporary)
        if digest(temporary) != record["sha256"]:
            raise ValueError("The ranked source artifact checksum has changed")
        payload = torch.load(temporary,map_location="cpu",weights_only=True)
        if payload.get("format") not in (FORMAT,precision.FORMAT):
            raise ValueError("Expected a metric contact or precision Stack actor")
        fine = payload["format"] == precision.FORMAT
        task = payload["task"]
        fields = stage_control.control_fields(task,payload,feedback,precision=fine,retry_monitor_sha256=retry_monitor_sha256)
        active, pin = fields["feedback"], fields.get("retry_monitor_sha256")
        saved = stage_control.settings(task,payload.get("feedback"),precision=fine)
        if (record.get("artifact_feedback",saved) != saved or ("retry_monitor_sha256" in record and
                record["retry_monitor_sha256"]!=stage_control.recorded_retry_fingerprint(payload))):
            raise ValueError("The ranked source receipt disagrees with its stored stage controls")
        if saved != active or payload.get("retry_monitor_sha256")!=pin:
            if active:
                payload["feedback"] = active
            else:
                payload.pop("feedback",None)
            if pin:
                payload["retry_monitor_sha256"] = pin
            else:
                payload.pop("retry_monitor_sha256",None)
            with temporary.open("wb") as stream:
                torch.save(payload,stream)
        module = precision if fine else coarse
        actor, meta = module.load_actor(temporary,task=task,device="cpu")
        if (actor_hash(actor) != record["weights_sha256"] or meta["stage"] != record["stage"] or
                stage_control.settings(task,meta.get("feedback"),precision=fine) != active or
                meta.get("retry_monitor_sha256")!=pin):
            raise ValueError("Published actor differs from the ranked weights, training stage or execution settings")
        signature = digest(temporary)
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
    return dict(record,path=str(destination),sha256=signature,artifact_feedback=active,source_sha256=record["sha256"],
                retry_monitor_sha256=pin)


def verify_publication(actual, ranked, selection, key, feedback, retry_monitor_sha256=None):
    """An old byte-copy receipt authenticates the source; newer receipts also pin its deployment recipe."""
    if actual["weights_sha256"] != ranked["weights_sha256"] or actual["stage"] != ranked["stage"]:
        raise ValueError("Published actor tensor fingerprint or training stage differs from the ranked candidate")
    if "published" not in selection:
        if actual["sha256"] != ranked["sha256"]:
            raise ValueError("Previously selected actor differs from its original development checksum")
        return actual
    receipt = selection["published"].get(key)
    if (not receipt or receipt.get("sha256") != actual["sha256"] or
            receipt.get("source_sha256",ranked["sha256"]) != ranked["sha256"] or
            any(receipt.get(k) != ranked.get(k) for k in ("weights_sha256","stage","label","updates","optimizer_updates")) or
            selection.get("feedback") != feedback or actual.get("artifact_feedback",{}) != feedback or
            receipt.get("artifact_feedback") != feedback or
            any(r.get("retry_monitor_sha256")!=retry_monitor_sha256 for r in (receipt,actual,selection))):
        raise ValueError("Published actor or stage controls differ from the frozen development receipt")
    return actual
