"""Determine which arms carried the task objects."""




def carried_arms(task, row):
    arms = ("right","left") if task == "sort" else ("right",)
    return [arm for arm in arms if row.get("handoff_held", {}).get(arm, False)]
