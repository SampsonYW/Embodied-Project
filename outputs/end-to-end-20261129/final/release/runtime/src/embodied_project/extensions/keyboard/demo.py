"""Operate the reference demonstrations through the keyboard extension."""
from embodied_project.controllers.demonstrations import DEMOS


def demonstration(initial, task):
    return DEMOS[task].actions(initial)


def check_demonstration(env):
    seed = DEMOS[env.unwrapped.task_id].seed
    observation, _ = env.reset(seed=seed)
    for _, action in demonstration(observation["joint_position"], env.unwrapped.task_id):
        _, reward, success, timeout, info = env.step(action)
        if success:
            metrics = info["task_metrics"]
            clearance = (f"clearance_cm={100 * metrics['cube_bottom_height_m']:.2f} "
                         if "cube_bottom_height_m" in metrics else "")
            print(f"task={env.unwrapped.task_id} seed={seed} steps={info['elapsed_steps']} reward={reward} "
                  f"{clearance}hold_steps={metrics['success_streak']}")
            return
        if timeout:
            break
    raise SystemExit("The demonstration did not complete the task.")
