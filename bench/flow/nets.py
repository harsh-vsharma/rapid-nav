"""
The networks of the benchmark, loaded once and shared by every variant (needs PyTorch).

FlowNetS and SEA-RAFT-S run through the same code as the robot (rapid_nav_perception:
FlowNetSRunner, StreamingSeaRaft). RAFT-Small is torchvision's, 12 iterations, inputs padded to
a multiple of 8 and the flow cropped back. Everything runs in fp32 unless amp is asked for:
TF32 is off and StreamingSeaRaft's fp16 autocast on CUDA is switched off per instance.
"""

import time

import numpy as np
import torch
import torch.nn.functional as F
from rapid_nav_perception.frame_route import FlowNetSRunner
from rapid_nav_perception.nets.flownets import load_flownets
from rapid_nav_perception.searaft import (load_searaft, resolve_checkpoint, sha256,
                                          StreamingSeaRaft)


class NoWarmStream:
    """A stream that reuses frame features but starts every pair from the regressed flow."""

    def __init__(self, stream):
        """Wrap a StreamingSeaRaft."""
        self.stream = stream

    def reset(self):
        """Start a new stream."""
        self.stream.reset()

    def compute(self, prev_rgb, curr_rgb):
        """Return the flow; the previous flow is dropped so no warm start happens."""
        self.stream.last_flow8 = None
        return self.stream.compute(prev_rgb, curr_rgb)


class RaftSmall:
    """torchvision RAFT-Small on HxWx3 uint8 pairs."""

    def __init__(self, path, device, iterations=12):
        """Load the state dict at path (raft_small C_T_V2)."""
        from torchvision.models.optical_flow import raft_small, Raft_Small_Weights

        model = raft_small(weights=None)
        model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
        self.model = model.to(device).eval()
        self.transforms = Raft_Small_Weights.C_T_V2.transforms()
        self.device = device
        self.iterations = int(iterations)

    def __call__(self, prev_rgb, curr_rgb):
        """Return the flow (H, W, 2) float32."""
        height, width = prev_rgb.shape[:2]

        def tensor(rgb):
            return torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1)[None]

        a, b = self.transforms(tensor(prev_rgb), tensor(curr_rgb))
        ph, pw = (-height) % 8, (-width) % 8
        a, b = a.to(self.device), b.to(self.device)
        if ph or pw:
            a = F.pad(a, (0, pw, 0, ph), mode='replicate')
            b = F.pad(b, (0, pw, 0, ph), mode='replicate')
        with torch.inference_mode():
            flow = self.model(a, b, num_flow_updates=self.iterations)[-1]
        return flow[0, :, :height, :width].permute(1, 2, 0).cpu().numpy().astype(np.float32)


class Nets:
    """FlowNetS, SEA-RAFT-S (cold and streams) and RAFT-Small on one device."""

    def __init__(self, device, flownets, searaft, raft, amp=False, threads=0):
        """Load the networks; flownets and raft are checkpoint paths, searaft a name or path."""
        if threads > 0:
            torch.set_num_threads(int(threads))
        torch.backends.cuda.matmul.allow_tf32 = bool(amp)
        torch.backends.cudnn.allow_tf32 = bool(amp)
        self.device = torch.device(device)
        self.amp = bool(amp) and self.device.type == 'cuda'
        self.flownets = FlowNetSRunner(load_flownets(flownets), self.device)
        searaft_path = resolve_checkpoint(searaft)
        self.searaft_net = load_searaft(str(searaft_path), self.device)
        self._cold = self.new_stream(iters=4, key_iters=4)
        self.raft = RaftSmall(raft, self.device)
        self.neuflow = None
        self.checkpoints = {
            'flownets': {'file': str(flownets).rsplit('/', 1)[-1], 'sha256': sha256(flownets)},
            'searaft': {'file': searaft_path.name, 'sha256': sha256(searaft_path)},
            'raft_small': {'file': str(raft).rsplit('/', 1)[-1], 'sha256': sha256(raft)},
        }

    def new_stream(self, warm=True, iters=2, key_iters=4):
        """Return a fresh streaming SEA-RAFT (shared weights)."""
        stream = StreamingSeaRaft(self.searaft_net, self.device, iters=iters, key_iters=key_iters)
        stream.amp = self.amp
        return stream if warm else NoWarmStream(stream)

    def cold(self, prev_rgb, curr_rgb):
        """SEA-RAFT-S without state: both frames encoded, 4 iterations, no warm start."""
        self._cold.reset()
        return self._cold.compute(prev_rgb, curr_rgb)

    def clock(self):
        """Return perf_counter seconds after waiting for the device."""
        if self.device.type == 'cuda':
            torch.cuda.synchronize()
        return time.perf_counter()

    def warm_up(self, frames, pairs=10):
        """Run every network on the first pairs once (not timed, not recorded)."""
        stream = self.new_stream()
        for i in range(min(pairs, len(frames) - 1)):
            a, b = frames[i], frames[i + 1]
            self.flownets(a, b)
            self.cold(a, b)
            stream.compute(a, b)
            self.raft(a, b)
        self.clock()


def environment(device):
    """Return library versions and the hardware names."""
    import platform

    import torchvision

    info = {
        'python': platform.python_version(),
        'torch': torch.__version__,
        'torchvision': torchvision.__version__,
        'numpy': np.__version__,
        'cuda': torch.version.cuda,
        'cudnn': torch.backends.cudnn.version(),
        'threads': torch.get_num_threads(),
        'cpu': platform.processor() or platform.machine(),
    }
    try:
        with open('/proc/cpuinfo') as stream:
            for line in stream:
                if line.startswith('model name'):
                    info['cpu'] = line.split(':', 1)[1].strip()
                    break
    except OSError:
        pass
    if str(device).startswith('cuda') and torch.cuda.is_available():
        info['gpu'] = torch.cuda.get_device_name(0)
    return info
