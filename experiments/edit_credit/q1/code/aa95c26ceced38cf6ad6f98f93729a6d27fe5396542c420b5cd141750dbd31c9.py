import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _probe_kernel(x_ptr, out_ptr, N, C, HW, BLOCK: tl.constexpr):
    # Probe: out[0] = tl.sum of a 4096-element tile of x (tests tl.sum on NPU).
    pid = tl.program_id(0)
    if pid == 0:
        offs = tl.arange(0, BLOCK)
        v = tl.load(x_ptr + offs)
        s = tl.sum(v)
        tl.store(out_ptr, s)


class ModelNew(nn.Module):
    def __init__(self, num_channels, num_groups):
        super().__init__()
        self.num_channels = num_channels
        self.num_groups = num_groups
        self.group_norm1 = nn.GroupNorm(num_groups, num_channels)
        self.group_norm2 = nn.GroupNorm(num_groups, num_channels)

    def forward(self, x):
        N, C, H, W = x.shape
        out = torch.empty_like(x)
        probe = torch.empty(1, dtype=torch.float32, device=x.device)
        _probe_kernel[(1,)](x, probe, N, C, H * W, BLOCK=4096, num_warps=4)
        out += probe
        return out
