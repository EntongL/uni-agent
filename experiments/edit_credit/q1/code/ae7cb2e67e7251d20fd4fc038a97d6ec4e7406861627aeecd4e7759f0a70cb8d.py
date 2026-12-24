import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_top2_kernel(X, Out, N,
                         BLOCK_SIZE: tl.constexpr):
    tl.static_assert(BLOCK_SIZE >= 2)
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + row * N + offs, mask=mask, other=float("-inf"))

    # Numerically-stable softmax along the row.
    m = tl.max(x, 0)
    e = tl.exp(x - m)
    s = tl.sum(e, 0)
    sm = e / s

    # Top-2 largest softmax values (descending), matching torch.topk(k=2) values.
    top1 = tl.max(sm, 0)
    m1 = (sm == top1).to(tl.float32)
    rem = tl.where(m1 > 0, float("-inf"), sm)
    top2 = tl.max(rem, 0)

    out_base = Out + row * 2
    tl.store(out_base + 0, top1)
    tl.store(out_base + 1, top2)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty((M, 2), device=x.device, dtype=x.dtype)
        # smallest power-of-2 block size >= N (N >= 2 for torch.topk(k=2))
        b = 1
        while b < N:
            b = b << 1
        _softmax_top2_kernel[(M,)](x, out, N, BLOCK_SIZE=b)
        return out
