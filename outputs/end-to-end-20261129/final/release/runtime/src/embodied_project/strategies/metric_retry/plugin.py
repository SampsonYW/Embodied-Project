"""Course and workbench adapter for the frozen monitored retry policy."""

from pathlib import Path
from embodied_project.policy import PolicyContext, PolicySpec
from embodied_project.policy.artifacts import digest
from embodied_project.strategies.control import DEVICE
from embodied_project.workspace import PROJECT_ROOT
from . import TASKS


def configure(task,options,root):
    from .policy import read_manifest
    path=root/options["artifact"]
    record=read_manifest(root,path,task)
    pinned=dict(options)
    for key,value in (("sha256",digest(path)),("base_sha256",record["base_sha256"]),
                      ("monitor_sha256",record["monitor_sha256"]),("vision_sha256",record["vision_sha256"])):
        if options.get(key,value)!=value:
            raise ValueError(f"Monitored policy fingerprint mismatch for {key}")
        pinned[key]=value
    return pinned


def build(context,options):
    from .policy import load_policy
    pinned=configure(context.task,options,context.root)
    return load_policy(context.root,pinned["artifact"],task=context.task,device=pinned["device"])


spec=PolicySpec("metric_retry","视觉监控单次重抓",build,TASKS,{
    "artifact":{"label":"重抓部署清单","required":True},"device":DEVICE,"sha256":{"label":"清单 SHA-256"},
    "base_sha256":{"label":"底层策略 SHA-256"},"monitor_sha256":{"label":"抓持监控 SHA-256"},
    "vision_sha256":{"label":"视觉模型清单 SHA-256"},
},resolve=configure,input_mode=lambda _:"camera",on_demand=True)


def course_policy(task,*,artifact,calibration,device="auto",root=PROJECT_ROOT):
    from embodied_project.data.adapters import JointCalibration
    from embodied_project.policy.course import CoursePolicy, DevicePredictor
    from embodied_project.tasks import TASKS as LAYOUTS
    root=Path(root)
    options=spec.configure(task,dict(artifact=str(artifact),device=device),root)
    policy=build(PolicyContext(task,root=root),options)
    layout=LAYOUTS[task]
    return CoursePolicy(layout,DevicePredictor(layout,policy,JointCalibration.from_file(calibration,layout)))
