import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_cos_kernel(X, Out,
                        M, N,
                        BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    x = tl.load(X + row * N + offs, mask=mask, other=float('-inf'))
    x = x.to(tl.float32)
    m = tl.max(x, 0)
    e = tl.exp(x - m)
    s = tl.sum(e, 0)
    p = e / s
    y = tl.cos(p)
    tl.store(Out + row * N + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        if x.dim() == 3:
            B, H, W = x.shape
            M = B * H
            N = W
        elif x.dim() == 2:
            M = x.shape[0]
            N = x.shape[1]
        else:
            M = x.numel() // x.shape[-1]
            N = x.shape[-1]
        BLOCK_N = triton.next_power_of_2(N)
        _softmax_cos_kernel[(M,)](x, out, M, N, BLOCK_N=BLOCK_N)
        return out
