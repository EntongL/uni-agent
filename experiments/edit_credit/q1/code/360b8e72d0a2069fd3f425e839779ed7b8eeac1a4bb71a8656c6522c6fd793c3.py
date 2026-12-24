import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mish_prod_kernel(X, Out, C, H, W, NROWS, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    r = pid // W
    c = r // C
    w = pid - r * W
    base = c * (C * H * W) + (r - c * C) * (H * W) + w
    acc = 1.0
    for i in range(0, H):
        x = tl.load(X + base + i * W)
        t = tl.math.exp(-x)
        tanh_sp = 2.0 / (1.0 + t) - 1.0
        acc = acc * (x * tanh_sp)
    tl.store(Out + pid, acc)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        B, C, H, W = x.shape
        out = torch.empty((B, C, W), device=x.device, dtype=x.dtype)
        N = B * C * W
        grid = (N,)
        _mish_prod_kernel[grid](x, out, C, H, W, B * C, BLOCK_SIZE=32)
        return out
