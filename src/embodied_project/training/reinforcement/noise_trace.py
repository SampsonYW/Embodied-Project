"""Fingerprint the common observation, command and actuator noise before a group of rollouts diverges."""
from hashlib import sha256

import numpy as np


class Prefix:
    """Exact streaming fingerprints of every deployment observation and command before intervention."""
    def __init__(self):
        self.parts = {name: sha256() for name in ("state", "rgb", "issued", "applied")}
        self.commands = 0
        self.noise_draws = []

    def add(self, part, name, value):
        arr = np.ascontiguousarray(value)
        h = self.parts[part]
        h.update(f"{name}|{arr.dtype.str}|{arr.shape}|".encode())
        h.update(memoryview(arr).cast("B"))

    def observation(self, obs, phase, physics, bodies):
        self.add("state", "clock", [self.commands, -1 if not phase else int(phase[0] == "right"),
                                    *([-1, -1, -1] if not phase else phase[1:])])
        self.add("state", "measured_q", obs["joint_position"])
        for i, robot in enumerate(physics.robots):
            self.add("state", f"dq{i}", robot.get_qvel())
        for i, (cube, body) in enumerate(zip(physics.cubes, bodies, strict=True)):
            self.add("state", f"cube{i}", cube.get_pose().to_transformation_matrix())
            self.add("state", f"velocity{i}", np.r_[body.linear_velocity, body.angular_velocity])
        self.add("rgb", "step", [self.commands])
        for camera, rgb in sorted(obs["images"].items()):
            self.add("rgb", camera, rgb)

    def actuator(self, original):
        # Observe the actual floating-point Gaussian draw *before* addition to the target.
        # Subtracting two float32 joint targets after the fact would include rounding.
        rng = original.rng
        draws = self.noise_draws

        class TapNormal:
            def normal(self, *args, **kwargs):
                sample = rng.normal(*args, **kwargs)
                draws.append(sha256(np.ascontiguousarray(sample)).digest())
                return sample

        if original.std_rad:
            original.rng = TapNormal()

        def traced(command):
            applied = original(command)
            self.add("issued", "q", command)
            self.add("applied", "q", applied)
            self.commands += 1
            if original.std_rad and self.commands != len(draws):
                raise ValueError("Expected one joint-noise vector for every physical command")
            return applied
        return traced

    def snapshot(self):
        return dict(steps=self.commands, **{k: h.hexdigest() for k, h in self.parts.items()})
