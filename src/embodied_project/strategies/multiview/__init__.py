"""Multi-camera feedback control for the three course tasks."""

COURSE_TASKS = ("lift", "stack", "sort")
DEVICE = {"label": "计算设备", "description": "自动选择可用的 CUDA 显卡或 CPU。",
          "type": "string", "default": "auto", "choices": ["auto", "cpu", "cuda"]}
