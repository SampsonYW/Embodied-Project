"""SAC with a fixed image encoder for multiview feature replay."""
from ..control.sac import Learner as JointLearner
from ..control.sac import ReplayBuffer, Transition, TwinQ, actor_loss, bellman_target, critic_loss


class Learner(JointLearner):
    def __init__(self, actor, state_size, options):
        super().__init__(actor, state_size, options, fixed_encoder=actor.backbone)
