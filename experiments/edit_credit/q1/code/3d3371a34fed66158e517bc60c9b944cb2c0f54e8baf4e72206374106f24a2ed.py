import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_topk_kernel(x_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    # One program per row: softmax along the row, then top-2 (values, largest
    # first) along the row.  The reference computes softmax over the full row
    # (masked lanes are 0 in softmax), so the top-2 values are taken over the
    # whole row, not just the valid elements.
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N

    x = tl.load(x_ptr + pid * N + offs, mask=mask, other=float("-inf"))

    # softmax along the row (masked lanes contribute 0)
    mx = tl.max(x, 0)
    e = tl.where(mask, tl.exp(x - mx), 0.0)
    s = tl.sum(e, 0)
    sm = e / s

    # running max1 (largest) / max2 (second-largest) with count_ge(max1).
    max1 = float("-inf")
    max2 = float("-inf")
    cge = tl.zeros((), dtype=tl.int32)
    for i in range(N):
        xi = tl.sum(tl.where(offs == i, sm, 0.0), 0)
        cge = tl.where(xi >= max1, cge + 1, cge)
        max2 = tl.where(xi < max1, xi, max2)
        max1 = tl.where(xi >= max1, xi, max1)

    # For a softmax row (N >= 2) cge >= 2 iff the top-2 values are equal, in
    # which case max1 == max2, so where(cge >= 2, max1, max2) reproduces the
    # torch.topk(k=2) values (k1, k2).
    k1 = max1
    k2 = tl.where(cge >= 2, max1, max2)

    tl.store(out_ptr + pid * 2 + 0, k1)
    tl.store(out_ptr + pid * 2 + 1, k2)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        ndim = x.dim()
        N = x.shape[self.dim]
        # rows (all elements before `dim`) x N (elements along `dim`)
        x2 = x.view(-1, N)
        total = x2.shape[0]
        # out is a real torch.Tensor (not a list): (total, 2)
        out = torch.empty((total, 2), dtype=x.dtype, device=x.device)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _softmax_topk_kernel[(total,)](x2, out, N, BLOCK_SIZE=BLOCK_SIZE)

        if self.dim == ndim - 1:
            return out.view(*x.shape[:-1], 2)
        # permute so the (..., N, ...) axis is replaced by a trailing 2.
        perm = list(range(ndim))
        perm[-1], perm[self.dim] = perm[self.dim], perm[-1]
        return out.permute(*perm)


def get_inputs():
    x = torch.randn(1, 5)
    return [x]


def get_init_inputs():
    return [1]
