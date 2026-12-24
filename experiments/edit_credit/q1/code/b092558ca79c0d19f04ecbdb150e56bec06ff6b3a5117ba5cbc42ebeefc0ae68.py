import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _max_reduce_kernel(X, Out, N, HW, CHANNELS, BLOCK: tl.constexpr):
    # X shape: (N, CHANNELS, H, W)
    # Reduce max over dim=CHANNELS -> (N, H, W)
    n = tl.program_id(0)
    hw = tl.program_id(1)
    base = n * HW
    off = hw * BLOCK + tl.arange(0, BLOCK)
    mask = off < HW
    acc = tl.full([BLOCK], float('-inf'), dtype=tl.float32)
    for c in range(CHANNELS):
        ptr = X + (base + c * HW) + off
        v = tl.load(ptr, mask=mask, other=float('-inf'))
        acc = tl.maximum(acc, v)
    tl.store(Out + base + off, acc, mask=mask)


@triton.jit
def _transpose_kernel(In, Out, N, HW, BLOCK: tl.constexpr):
    # In shape: (N, HW)  -> Out shape: (HW, N)
    # Out[k, j] = In[j, k]
    k = tl.program_id(0)
    j = tl.program_id(1)
    idx = tl.arange(0, BLOCK)
    mask = idx < N
    v = tl.load(In + j * HW + k, mask=mask, other=0)
    tl.store(Out + k * N + j, v)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        HW = H * W
        out1 = torch.empty((N, HW), dtype=x.dtype, device=x.device)
        BLOCK = 256
        grid1 = (N, triton.cdiv(HW, BLOCK))
        _max_reduce_kernel[(grid1)](x, out1, N, HW, C, BLOCK)
        out = torch.empty((HW, N), dtype=x.dtype, device=x.device)
        grid2 = (HW, N)
        _transpose_kernel[(grid2)](out1, out, N, HW, BLOCK)
        return out
