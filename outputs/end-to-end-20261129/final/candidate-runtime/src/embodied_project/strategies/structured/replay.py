"""Contiguous FP32 replay for the small structured controller observations."""
import numpy as np
import torch


class ReplayBuffer:
    def __init__(self, capacity, history, object_shape, proprio_size, state_size, action_size):
        self.history = history
        self.object_shape = object_shape
        self.object_size = int(np.prod(object_shape))
        self.frame_size = self.object_size + proprio_size
        self.widths = (history*self.frame_size, self.frame_size, state_size, state_size, action_size, 1, 1)
        self.rows = np.empty((capacity, sum(self.widths)), np.float32)
        self.cursor = self.size = 0

    def inputs(self, windows):
        features = windows[..., :self.object_size].unflatten(-1, self.object_shape)
        return features, windows[..., self.object_size:]

    def add(self, windows, next_frames, states, next_states, actions, rewards, terminals):
        # For a terminal or time limit, next_frames still contains the last physical observation.
        count = len(actions)
        batch = np.concatenate((windows.reshape(count, -1), next_frames, states, next_states,
                                actions, rewards[:, None], terminals[:, None]), axis=1)
        capacity = len(self.rows)
        keep = min(count, capacity)
        indices = (self.cursor + np.arange(count-keep, count)) % capacity
        self.rows[indices] = batch[-keep:]
        self.cursor = (self.cursor + count) % capacity
        self.size = min(capacity, self.size + count)

    def sample(self, rng, count, device):
        ids = rng.integers(self.size, size=count)
        return torch.as_tensor(self.rows[ids], device=device)

    def unpack(self, batch):
        count = len(batch)
        window, following, state, next_state, action, reward, terminal = batch.split(self.widths, dim=1)
        window = window.reshape(count, self.history, self.frame_size)
        # Adjacent causal windows overlap in exactly H-1 frames, including start padding.
        next_window = torch.cat((window[:, 1:], following[:, None]), dim=1)
        return self.inputs(window), self.inputs(next_window), state, next_state, action, reward[:, 0], terminal[:, 0]
