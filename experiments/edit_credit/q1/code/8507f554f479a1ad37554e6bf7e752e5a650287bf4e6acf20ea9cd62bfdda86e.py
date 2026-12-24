import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log2_max_kernel(x_ptr, out_ptr, HW, C, BLOCK: tl.constexpr):
    # x has shape [B, C, HW] (channels contiguous in memory).
    # Reference: torch.max(torch.log2(x), dim=1) -> max over the C channels,
    # output shape [B, HW] flattened to [B*HW].
    # Each program handles one (row, hw) position and reduces over C channels.
    pid = tl.program_id(0)  # linear index into [B*HW], i.e. row*HW + hw
    row = pid // HW
    hw = pid % HW
    acc = float('-inf')
    for c in range(C):
        vals = tl.load(x_ptr + (row * C + c) * HW + hw)
        v = tl.math.log2(vals)
        acc = tl.maximum(acc, v)
    tl.store(out_ptr + pid, acc)


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super().__init__()
        self.input_shape = input_shape

    def forward(self, x):
        B, C, H, W = x.shape
        HW = H * W
        out = torch.empty((B * HW,), device=x.device, dtype=x.dtype)
        _log2_max_kernel[(B * HW,)](x, out, HW, C)
        return out
