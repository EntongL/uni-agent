import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log2_max_kernel(x_ptr, out_ptr, HW, C, total, BLOCK: tl.constexpr):
    # x has shape [B, C, HW] (channels contiguous in memory).
    # Reference: torch.max(torch.log2(x), dim=1) -> max over the C channels,
    # output shape [B, HW] flattened to [B*HW].
    # Fixed grid of 256 programs; each loops over tiles of positions.
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    for pos in range(pid, total, nprog):
        row = pos // HW
        hw = pos % HW
        acc = float('-inf')
        for c in range(C):
            vals = tl.load(x_ptr + (row * C + c) * HW + hw)
            v = tl.math.log2(vals)
            acc = tl.maximum(acc, v)
        tl.store(out_ptr + pos, acc)


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super().__init__()
        self.input_shape = input_shape

    def forward(self, x):
        B, C, H, W = x.shape
        HW = H * W
        total = B * HW
        out = torch.empty((total,), device=x.device, dtype=x.dtype)
        _log2_max_kernel[(256,)](x, out, HW, C, total, BLOCK=128)
        return out
