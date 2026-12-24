import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bitonic_merge(x, size, BLOCK_N: tl.constexpr):
    # One bitonic merge stage over a 1D register tile of BLOCK_N (power of two).
    # Standard bitonic network, ascending order.  size is a power of two, size <= BLOCK_N.
    rn = tl.arange(0, BLOCK_N)
    i = rn
    j = rn + size
    d = (i // size) & 1
    xa = tl.where(i < BLOCK_N, tl.gather(x, i), 0.0)
    xj = tl.where(j < BLOCK_N, tl.gather(x, j), 0.0)
    xlo = tl.minimum(xa, xj)
    xhi = tl.maximum(xa, xj)
    xlo = tl.where(d == 0, xlo, xhi)
    xhi = tl.where(d == 0, xhi, xlo)
    x = tl.where(i < BLOCK_N, xlo, x)
    x = tl.where(j < BLOCK_N, xhi, x)
    return x


@triton.jit
def _sort_asc(x, BLOCK_N: tl.constexpr):
    # In-register ascending bitonic sort of a 1D tile of BLOCK_N (power of two).
    size = 2
    while size <= BLOCK_N:
        x = _bitonic_merge(x, size, BLOCK_N)
        size = size * 2
    return x


@triton.jit
def _fused_linear_tanh_sort_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    N, K,
    BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    # One program handles one input row.  Computes the linear projection for the
    # row, applies tanh, then fully sorts the N output values in ascending order
    # in registers.  Avoids tl.dot (unreliable on this NPU) by reducing over K.
    row = tl.program_id(0)
    rn = tl.arange(0, BLOCK_N)
    x_row = tl.load(x_ptr + row * K + tl.arange(0, BLOCK_K))
    nmask = rn < N
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        w_blk = tl.load(w_ptr + rn[:, None] * K + (k0 + tl.arange(0, BLOCK_K))[None, :],
                        mask=nmask[:, None], other=0.0)
        acc += tl.sum(w_blk * x_row[None, :], axis=1)
    bias = tl.load(b_ptr + rn, mask=nmask, other=0.0)
    acc = tl.where(nmask, acc + bias, 0.0)
    y = tl.math.tanh(acc)
    y = _sort_asc(y, BLOCK_N)
    tl.store(out_ptr + row * N + rn, y, mask=nmask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        B = x.shape[0]
        N = self.linear.weight.shape[0]
        K = self.linear.weight.shape[1]
        out = torch.empty((B, N), dtype=x.dtype, device=x.device)
        BLOCK_N = triton.next_power_of_2(N)
        BLOCK_K = triton.next_power_of_2(K)
        _fused_linear_tanh_sort_kernel[(B,)](
            x, self.linear.weight, self.linear.bias, out,
            N, K,
            BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        )
        return out
