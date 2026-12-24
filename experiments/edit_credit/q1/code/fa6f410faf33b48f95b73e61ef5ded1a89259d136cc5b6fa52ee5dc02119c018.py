import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mish_kernel(X, Y, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask, other=0.0)
    # mish(x) = x * tanh(x/2)  (mathematically identical to x*sigmoid(x))
    m = x * tl.tanh(x * 0.5)
    tl.store(Y + offs, m, mask=mask)


@triton.jit
def _avgpool1d_kernel(M, Out, L, BLOCK_SIZE: tl.constexpr):
    pid_b = tl.program_id(0)
    pid_o = tl.program_id(1)
    offs = pid_o * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < (L // 2)
    base = pid_b * L
    i0 = base + offs * 2
    i1 = i0 + 1
    m0 = tl.load(M + i0, mask=mask, other=0.0)
    m1 = tl.load(M + i1, mask=mask, other=0.0)
    res = (m0 + m1) * 0.5
    tl.store(Out + pid_b * (L // 2) + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        B, L = x.shape
        OL = L // 2
        N = B * L
        m = torch.empty((N,), dtype=x.dtype, device=x.device)
        _mish_kernel[(N + 255) // 256](x, m, N, BLOCK_SIZE=256)
        out = torch.empty((B, OL), dtype=x.dtype, device=x.device)
        _avgpool1d_kernel[(B, (OL + 255) // 256)](m, out, L, BLOCK_SIZE=256)
        return out
