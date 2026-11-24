"""Seed-0 Lift demonstration driven by joint targets."""

from embodied_project.sim.constants import ARM_INDEX

RIGHT = ARM_INDEX["right"]
DEMO_SEED = 0
# Calibrated for the default task and seed 0. Each row is a joint target in radians.
ABOVE = (0.140420, -0.067230, 0.118326, 1.519706, 0.0, 1.0)
AT_CUBE = (0.140421, 0.019309, 0.402684, 1.148809, 0.0, 1.0)
CLOSED = 0.12


def demonstration(initial):
    action = initial.copy()
    for phase, pose, duration in (
        ("移到方块上方", ABOVE, 28),
        ("下降", AT_CUBE, 25),
        ("夹紧", (*AT_CUBE[:5], CLOSED), 25),
        ("抬升", (*ABOVE[:5], CLOSED), 36),
    ):
        start = action[RIGHT].copy()
        for step in range(1, duration + 1):
            fraction = min(1.0, step / (duration * 0.75))
            action[RIGHT] = start + (pose - start) * fraction
            yield phase, action


def check_demonstration(env):
    observation, _ = env.reset(seed=DEMO_SEED)
    for _, action in demonstration(observation["joint_position"]):
        _, reward, success, timeout, info = env.step(action)
        if success:
            metrics = info["task_metrics"]
            print(f"seed={DEMO_SEED} steps={info['elapsed_steps']} reward={reward} "
                  f"clearance_cm={100 * metrics['cube_bottom_height_m']:.2f} "
                  f"hold_steps={metrics['success_streak']}")
            return
        if timeout:
            break
    raise SystemExit("The seed-0 demonstration did not complete Lift.")
