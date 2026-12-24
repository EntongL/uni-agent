import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log2_max_kernel(X, Out, C, HW, BLOCK_HW: tl.constexpr):
    b = tl.program_id(0)
    base = X + b * C * HW
    acc = float("-inf")
    for c in range(C):
        for hw in range(0, HW, BLOCK_HW):
            offs = hw + tl.arange(0, BLOCK_HW)
            mask = offs < HW
            x = tl.load(base + c * HW + offs, mask=mask, other=1.0)
            v = tl.math.log2(x)
            m = tl.max(v)
            acc = tl.maximum(acc, m)
    tl.store(Out + b, acc)


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super().__init__()
        self.input_shape = input_shape

    def forward(self, x):
        x = x.contiguous()
        batch = x.shape[0]
        channels = x.shape[1]
        hw = x.shape[2] * x.shape[3]
        out = torch.empty((batch,), device=x.device, dtype=x.dtype)
        BLOCK_HW = 256
        _log2_max_kernel[(batch,)](
            x, out, channels, hw, BLOCK_HW=BLOCK_HW,
        )
        return out
