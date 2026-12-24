import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mask_kernel(X, OUT, THRESH, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    x = tl.load(X + offs)
    m = x >= THRESH
    tl.store(OUT + offs, m)


@triton.jit
def _argsort_kernel(X, OUT, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    x = tl.load(X + row * N + offs)
    idx = offs
    for s in tl.static_range(2, BLOCK_SIZE, 2):
        for k in tl.static_range(s, 2, -2):
            j = offs - k
            swap = (j & s) == 0
            jneg = tl.where(j >= 0, j, offs)
            xj = tl.gather(x, jneg, 0)
            idj = tl.gather(idx, jneg, 0)
            cmp = (xj < x) | ((xj == x) & (idj < idx))
            ex = tl.where(swap, cmp, ~cmp)
            xs = tl.where(swap, xj, x)
            is_ = tl.where(swap, idj, idx)
            xs = tl.where(ex, xs, tl.gather(xs, jneg, 0))
            is_ = tl.where(ex, is_, tl.gather(is_, jneg, 0))
            x = tl.where(swap, xs, x)
            idx = tl.where(swap, is_, idx)
    tl.store(OUT + row * N + offs, idx)


class ModelNew(nn.Module):
    def __init__(self, threshold):
        super().__init__()
        self.threshold = threshold

    def forward(self, x):
        N = x.numel()
        mask = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        _mask_kernel[(triton.cdiv(N, 128),)](x, mask, self.threshold, N, BLOCK_SIZE=128)
        work = x.contiguous()
        idx = torch.empty_like(x)
        _argsort_kernel[(x.shape[0],)](work, idx, x.shape[1], BLOCK_SIZE=x.shape[1])
        return mask, idx
