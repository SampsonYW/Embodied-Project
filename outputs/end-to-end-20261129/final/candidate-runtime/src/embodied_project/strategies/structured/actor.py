"""Small recurrent joint controller. Its inputs contain no pixels or simulator state."""
import torch
from torch import nn

from ..control.recurrent import sample_action
from .geometry import FIELDS, OBJECTS


class ObjectActor(nn.Module):
    def __init__(self, contract):
        super().__init__()
        self.contract = contract
        width = len(contract.layout.cameras) * len(OBJECTS) * len(FIELDS) + contract.proprio_size
        self.fusion = nn.Sequential(nn.Linear(width, 96), nn.LayerNorm(96), nn.SiLU())
        self.memory = nn.GRU(96, 96, batch_first=True)
        self.mean = nn.Linear(96, contract.actions)
        self.log_std = nn.Linear(96, contract.actions)
        nn.init.zeros_(self.log_std.weight)
        nn.init.constant_(self.log_std.bias, -2.5)

    def distribution(self, objects, proprio):
        encoded = self.fusion(torch.cat((objects.flatten(2).float(), proprio), dim=-1))
        _, hidden = self.memory(encoded)
        return self.mean(hidden[-1]), self.log_std(hidden[-1]).clamp(-5, 1)

    def forward(self, objects, proprio):
        mean, _ = self.distribution(objects, proprio)
        return mean.tanh()

    def sample(self, objects, proprio):
        return sample_action(*self.distribution(objects, proprio))
