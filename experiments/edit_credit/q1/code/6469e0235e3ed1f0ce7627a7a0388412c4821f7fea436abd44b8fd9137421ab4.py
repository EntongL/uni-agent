import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bitonic_sort_asc(x, BLOCK_N: tl.constexpr):
    # In-register ascending bitonic sort of a 1D tile of BLOCK_N (power of two).
    # Standard bitonic network using only reshape / min / max / where.
    size = 2
    while size <= BLOCK_N:
        half = size // 2
        # Reshape (BLOCK_N,) -> (BLOCK_N // size, half, size) and transpose so the
        # two halves of each `size` block line up as the innermost dim: (..., size, 2).
        x = tl.reshape(x, (BLOCK_N // size, half, size))
        x = tl.trans(x, (0, 2, 1))
        x = tl.reshape(x, (BLOCK_N // size, size, 2))
        a = tl.reshape(x, (BLOCK_N // size, size, 1))
        b = tl.reshape(x, (BLOCK_N // size, 1, size))
        # Direction: ascending for even `size` blocks, descending for odd ones.
        # (b - a) > 0 selects the descending (reversed) comparison direction.
        less = (b - a) > 0
        xlo = tl.where(less, b, a)
        xhi = tl.where(less, a, b)
        # Reassemble (..., size, 2) from the per-pair lo/hi and flatten back.
        x = tl.reshape(tl.join(xlo, xhi), (BLOCK_N // size, size, 2))
        x = tl.reshape(x, (BLOCK_N,))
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
    y = _bitonic_sort_asc(y, BLOCK_N)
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
