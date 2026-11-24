from __future__ import annotations

import numpy as np
import pytest

from embodied_project.sim.envs.lift import LiftTaskConfig
from embodied_project.sim.settings import SimulationConfig


def test_simulation_frequency_ratio() -> None:
    config = SimulationConfig(sim_hz=240, control_hz=20)
    assert config.sim_steps_per_control == 12
    assert config.sim_dt_s == pytest.approx(1 / 240)
    assert config.control_dt_s == pytest.approx(1 / 20)


def test_invalid_frequency_ratio_is_rejected() -> None:
    with pytest.raises(ValueError, match="divisible"):
        SimulationConfig(sim_hz=240, control_hz=17)


def test_lift_reset_sampling_is_seeded() -> None:
    config = LiftTaskConfig()
    first = config.sample_cube_xy(np.random.default_rng(7))
    second = config.sample_cube_xy(np.random.default_rng(7))
    different = config.sample_cube_xy(np.random.default_rng(8))
    np.testing.assert_array_equal(first, second)
    assert not np.array_equal(first, different)
