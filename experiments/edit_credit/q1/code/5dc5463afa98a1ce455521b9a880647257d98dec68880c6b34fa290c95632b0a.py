import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_tanh_kernel(
    x_ptr, w_ptr, b_ptr, y_ptr,
    N, K,
    BN: tl.constexpr, BK: tl.constexpr,
):
    # one program per (row, out-feature tile). K-loop GEMM -> bias -> tanh.
    row = tl.program_id(0)
    oc = tl.program_id(1)
    offs_n = oc * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    x_ptrs = x_ptr + row * K + offs_k
    w_ptrs = w_ptr + offs_n[None, :] * K + offs_k[:, None]  # (BK, BN)
    acc = tl.zeros((BN,), dtype=x_ptr.dtype.element_ty)
    for _ in range(0, K, BK):
        a = tl.load(x_ptrs)            # (BK,)
        bmat = tl.load(w_ptrs)         # (BK, BN)
        acc += tl.sum(a[:, None] * bmat, 0)
        x_ptrs += BK
        w_ptrs += BK
    bias = tl.load(b_ptr + offs_n)
    z = acc + bias
    # tanh(z) = 1 - 2/(exp(2z)+1), numerically stable for z in [-20, 20]
    e = tl.exp(2.0 * z)
    y = 1.0 - 2.0 / (e + 1.0)
    tl.store(y_ptr + row * N + offs_n, y)


@triton.jit
def _bitonic_sort_rows_kernel(
    y_ptr, out_ptr,
    N,
):
    # Bitonic sort one row of 512 floats, ascending. A single program holds the
    # whole row as (16, 32); every compare is a local (no cross-lane) min/max so
    # the per-program working set stays tiny. N is 512 for this operator.
    row = tl.program_id(0)
    base = row * N
    i = tl.arange(0, 16)
    j = tl.arange(0, 32)
    A = tl.load(y_ptr + base + i[:, None] * 32 + j[None, :])  # (16, 32)

    for p in tl.range(2, 512, 2):
        for q in tl.range(p, 1, -2):
            idx = i[:, None] * 32 + j[None, :]   # (16, 32)
            other = idx ^ p
            oi = other // 32                      # (16, 32) partner row
            mask = i[:, None] == oi               # (16, 32)

            # partner value tile: gather A's partner row into every lane
            partner = tl.sum(tl.where(mask, A, 0), 0)   # (32,)
            # my own row broadcast to (16,32)
            mine = tl.sum(tl.where(i[:, None] == i[:, None], A, 0), 0)  # (32,)
            mine = tl.broadcast_to(mine, A.shape)

            swap = (idx & q) != 0
            part = (idx ^ q) < idx
            direction = swap ^ part               # 1 -> ascending

            cmpm = tl.where(direction, mine, -mine)
            cmpo = tl.where(direction, partner, -partner)
            lo = tl.minimum(cmpm, cmpo)
            hi = tl.maximum(cmpm, cmpo)
            res = tl.where(direction, lo, -lo)    # (16,32)
            A = tl.where(mask, res, A)

    tl.store(out_ptr + base + i[:, None] * 32 + j[None, :], A)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        B, K = x.shape
        N = self.linear.weight.shape[0]

        w = self.linear.weight
        b = self.linear.bias

        y = torch.empty((B, N), dtype=x.dtype, device=x.device)
        BN, BK = 32, 32
        grid = (B, triton.cdiv(N, BN))
        _linear_tanh_kernel[grid](x, w, b, y, N, K, BN=BN, BK=BK)

        out = torch.empty_like(y)
        _bitonic_sort_rows_kernel[(B,)](y, out, N)
        return out
