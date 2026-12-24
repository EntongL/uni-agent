import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mish_kernel(X, Mid, total, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < total
    x = tl.load(X + offs, mask=mask, other=0.0)
    # match torch float32 sigmoid: 1 / (1 + exp(-x))
    ex = tl.exp(-x)
    sig = 1.0 / (1.0 + ex)
    y = x * sig
    tl.store(Mid + offs, y, mask=mask)


@triton.jit
def _avgpool_kernel(Mid, Out, M, BLOCK_SIZE: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_n = pid_n * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    base = pid_m * M
    out_off = pid_m * (M // 2)
    n_mask = offs_n < (M // 2)
    a = tl.load(Mid + base + 2 * offs_n, mask=n_mask, other=0.0)
    b = tl.load(Mid + base + 2 * offs_n + 1, mask=n_mask, other=0.0)
    y = (a + b) * 0.5
    tl.store(Out + out_off + offs_n, y, mask=n_mask)


class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        B, M = x.shape
        dev = x.device
        mid = torch.empty((B, M), device=dev, dtype=x.dtype)
        out = torch.empty((B, M // 2), device=dev, dtype=x.dtype)
        total = B * M
        BS1 = 256
        _mish_kernel[(triton.cdiv(total, BS1),)](x, mid, total, BLOCK_SIZE=BS1)
        BS2 = 256
        _avgpool_kernel[(B, triton.cdiv(M // 2, BS2))](mid, out, M, BLOCK_SIZE=BS2)
        return out
