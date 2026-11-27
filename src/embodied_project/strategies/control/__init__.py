"""Shared contracts for the course joint-control strategies."""
from embodied_project.tasks import TASKS

COURSE_TASKS = tuple(name for name, layout in TASKS.items() if layout.course_benchmark)
DEVICE = {"label": "计算设备", "description": "自动选择可用的 CUDA 显卡或 CPU。",
          "type": "string", "default": "auto", "choices": ["auto", "cpu", "cuda"]}
