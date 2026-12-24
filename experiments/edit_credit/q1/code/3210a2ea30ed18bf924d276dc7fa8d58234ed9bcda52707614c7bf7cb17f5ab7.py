import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log2_max_kernel(x_ptr, out_ptr, HW, BLOCK: tl.constexpr):
    # Each program handles one (row, channel) pair.
    # Output is flat of size B*C*HW; out index = row*C + c, which matches
    # the contiguous reshape of the max over dim=1.
    pid = tl.program_id(0)
    # We launch B*C programs. pid encodes (row, c) with c fastest:
    # out flat index = row * C + c. But input layout is [B, C, H, W]
    # so x offset for (row, c) is (row*C + c) * HW. Same linear index.
    base = x_ptr + pid * HW
    acc = float('-inf')
    for start in range(0, HW, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < HW
        vals = tl.load(base + offs, mask=mask, other=float('-inf'))
        v = tl.math.log2(vals)
        acc = tl.maximum(acc, tl.max(v, axis=0))
    tl.store(out_ptr + pid, acc)


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super().__init__()
        self.input_shape = input_shape

    def forward(self, x):
        B, C, H, W = x.shape
        HW = H * W
        out = torch.empty((B * C * HW,), device=x.device, dtype=x.dtype)
        BLOCK = 128
        while BLOCK < HW and BLOCK < 1024:
            BLOCK *= 2
        _log2_max_kernel[(B * C,)](x, out, HW, BLOCK=BLOCK)
        return out
