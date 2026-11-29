"""Task identities and observation layouts shared by simulation, data and policy."""
from dataclasses import dataclass

from .conventions import JOINT_NAMES


@dataclass(frozen=True)
class TaskLayout:
    task: str
    arms: tuple[str, ...]
    course_benchmark: bool = True

    @property
    def cameras(self):
        return ("front", *(f"{arm}_wrist" for arm in self.arms))

    @property
    def gym_id(self):
        return f"SO101{self.task.title()}-v0"

    def course_camera(self, name):
        return "wrist" if self.arms == ("right",) and name == "right_wrist" else name

    @property
    def joint_fields(self):
        if len(self.arms) == 1:
            return tuple(f"{joint}.pos" for joint in JOINT_NAMES)
        return tuple(f"{arm}_{joint}.pos" for arm in self.arms for joint in JOINT_NAMES)


TASKS = {layout.task: layout for layout in (
    TaskLayout("lift", ("right",)),
    TaskLayout("stack", ("right",)),
    TaskLayout("sort", ("left", "right")),
    TaskLayout("tower", ("right",), course_benchmark=False),
)}
