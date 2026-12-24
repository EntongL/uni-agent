import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log2_max_kernel(X, Out, C, HW, BLOCK_HW: tl.constexpr):
    pid = tl.program_id(0)
    b = pid // HW
    hw = pid % HW
    base = X + b * C * HW
    acc = float("-inf")
    for c in range(C):
        x = tl.load(base + c * HW + hw)
        v = tl.math.log2(x)
        acc = tl.maximum(acc, v)
    tl.store(Out + b * HW + hw, acc)


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super().__init__()
        self.input_shape = input_shape

    def forward(self, x):
        x = x.contiguous()
        batch = x.shape[0]
        channels = x.shape[1]
        height = x.shape[2]
        width = x.shape[3]
        hw = height * width
        out = torch.empty((batch, height, width), device=x.device, dtype=x.dtype)
        _log2_max_kernel[(batch * hw,)](
            x, out, channels, hw, BLOCK_HW=1,
        )
        return out
