"""Load the validation-selected front RGB localizer once when a task begins."""
import json
from pathlib import Path

import numpy as np

from embodied_project.policy.artifacts import digest
from embodied_project.strategies.structured.geometry import OBJECTS
from embodied_project.workspace import PROJECT_ROOT
from .supervised_front import load_front, predict_supervised_batch, single_readings


TASK_MANIFEST_FORMAT = 'taskwise_supervised_front_v1'


class FrontLocalizer:
    def __init__(self, colors, networks=(), calibrated=None):
        self.supported_colors = tuple(colors)
        self.networks = tuple(networks)
        self.calibrated = calibrated

    def predict(self, rgb, colors=None):
        """Return per-color probability and optional XY in world metres from one uint8 HWC RGB."""
        return single_readings(self.predict_batch(np.asarray(rgb)[None], colors))

    def predict_batch(self, images, colors=None):
        """Per color return world XY [N,2], probability [N] and acceptance [N]."""
        colors = self.supported_colors if colors is None else tuple(colors)
        if len(set(colors)) != len(colors) or not set(colors).issubset(self.supported_colors):
            raise ValueError(f'Unsupported or duplicate color {colors}. Trained colors: {self.supported_colors}')
        if self.calibrated is None:
            return predict_supervised_batch(self.networks, images, colors)
        return self.calibrated.predict_batch(images, colors)


def load_task_front(manifest, task, device='cpu', *, project_root=PROJECT_ROOT):
    """Check artifact identities and resolve a single trained model or a mean of compatible networks."""
    manifest = Path(manifest).resolve()
    data = json.loads(manifest.read_bytes())
    if data.get('format') != TASK_MANIFEST_FORMAT or task not in data.get('tasks', {}):
        raise ValueError(f'No supervised front model for {task} in {manifest}')
    if 'base_root' in data:
        project_root = manifest.parent / data['base_root']
    entry = data['tasks'][task]
    members = entry.get('members', [entry])
    if not members:
        raise ValueError('The task has no front-camera checkpoint')
    networks = []
    calibrated = None
    for m in members:
        path = manifest.parent / m['weights']
        if digest(path) != m['sha256']:
            raise ValueError(f'Front-camera checkpoint for {task} has changed')
        kind = m.get('kind', 'task')
        if kind == 'calibrated':
            from embodied_project.strategies.metric_contact.front_visibility import FrontSensor
            from embodied_project.strategies.metric_contact.vision import MetricSensor

            base = MetricSensor(project_root, manifest.parent / m['base_bundle'], device)
            if len(members) != 1 or base.task != task or base.bundle_sha256 != m['base_sha256']:
                raise ValueError(f'Calibrated front model base does not match {task}')
            calibrated = FrontSensor(base, path, device)
        elif kind in ('task', 'shared'):
            net = load_front(path, device)
            if (kind == 'task' and net.fit_tasks != (task,)) or (net.fit_tasks and task not in net.fit_tasks):
                raise ValueError(f'Checkpoint task {net.fit_tasks} does not match {task}')
            networks.append(net.requires_grad_(False))
        else:
            raise ValueError(f'Unknown front-camera model kind {kind}')
    permitted = set(calibrated.colors) if calibrated else set.intersection(*(set(n.supported_colors) for n in networks))
    colors = tuple(entry.get('colors', [c for c in OBJECTS if c in permitted]))
    if not colors or colors != tuple(c for c in OBJECTS if c in colors and c in permitted):
        raise ValueError(f'Unsupported front-camera colors for {task}')
    return FrontLocalizer(colors, networks, calibrated)
