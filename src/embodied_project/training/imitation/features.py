"""Encode demonstration records and preserve their source paths."""
import os
from pathlib import Path

import numpy as np

from embodied_project.conventions import ARM_INDEX
from embodied_project.policy.contract import Contract


COLUMNS = ("obs","actions","raw_delta_rad","seed","arm","phase")


def source_location(root, supplied):
    # Keep the project entry point in artifacts even when the file lives on a mounted volume.
    # abspath normalizes "." and ".." without resolving the final symlink.
    entry=Path(os.path.abspath(root/supplied))
    reference=entry.relative_to(root).as_posix() if entry.is_relative_to(root) else str(entry)
    return entry.resolve(),reference


def pack(rows, *, physical=False):
    if not rows:
        raise ValueError("No qualifying local contact supervision")
    columns=COLUMNS+(("nominal_rad","issued_rad","measured_rad") if physical else ())
    return {k:np.asarray(col,dtype=np.int64 if k in ("seed","arm","phase") else np.float32)
            for k,col in zip(columns,zip(*rows),strict=True)}


class CachedNominal:
    """Present this tick's single planner call to the teacher, without advancing its clock."""
    def __init__(self, student, task):
        self.student=student
        self.planner=student.planner
        self.contract=Contract.nominal(task)
        self.observe_action=None
        self.phase=None
        self.command=None

    @property
    def diagnostics(self):
        return self.student.diagnostics

    def __call__(self, obs):
        if self.phase and self.phase[1] in (1,2,3,5,6):
            arm,index,_,_=self.phase
            nominal=self.command[ARM_INDEX[arm]]
            self.observe_action(arm,index,None,nominal,nominal)
        return self.command.copy()
