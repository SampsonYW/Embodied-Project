"""RGB observation adapter for the multiview actor."""
from embodied_project.policy.observations import camera_observation
from embodied_project.sim.camera_effects import apply_mounts, image_observation
from ..control.simulation import CAMERA_RANGES, Case, PhysicsEpisode, sample_case, shaped_reward


class SimEpisode(PhysicsEpisode):
    def __init__(self, env, contract, case, noise):
        super().__init__(env, contract, case, noise)
        apply_mounts(env, case.mounts)

    def observe(self, state):
        images = self.env.unwrapped.capture_images(self.contract.layout.cameras)
        return image_observation(camera_observation(state, images), self.case.optics)
