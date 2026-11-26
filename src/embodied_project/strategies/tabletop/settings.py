"""Settings shared by the tabletop trainer and its inference adapter."""
TASKS = ("lift", "stack", "sort")
DEFAULT_ESTIMATOR = "outline"
ESTIMATOR_OPTION = {"type": "string", "label": "视觉估计器插件 ID（留空使用模型默认值）"}
