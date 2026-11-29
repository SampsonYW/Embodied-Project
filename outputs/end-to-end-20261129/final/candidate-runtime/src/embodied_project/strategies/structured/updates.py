"""Execute the same SAC step eagerly or as a fixed-shape CUDA training graph."""
import torch

from ..control.sac import Learner as JointLearner


class Learner:
    def __init__(self, actor, state_size, options, replay):
        device = next(actor.parameters()).device
        capture = device.type == "cuda" and options["cuda_graphs"]
        self.sac = JointLearner(actor, state_size, options, capturable=capture)
        self.unpack = replay.unpack
        self.stream = torch.cuda.Stream(device=device) if capture else None
        self.warmup_left = 3
        self.graph = None

    def update(self, rows, *, report=True):
        if self.stream is None:
            return self.sac.update(self.unpack(rows), report=report)
        if self.warmup_left:
            # Initialize cuDNN and Adam on the capture stream using real training updates.
            caller = torch.cuda.current_stream(rows.device)
            self.stream.wait_stream(caller)
            with torch.cuda.stream(self.stream):
                losses = self.sac.step(self.unpack(rows))
            caller.wait_stream(self.stream)
            self.warmup_left -= 1
        else:
            if self.graph is None:
                self.input = rows.clone()
                self.graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self.graph, stream=self.stream):
                    self.output = self.sac.step(self.unpack(self.input))
            else:
                self.input.copy_(rows)
            # Capture records kernels. This replay performs the update on the capture call too.
            self.graph.replay()
            losses = self.output
        return self.sac.metrics(losses) if report else {}
