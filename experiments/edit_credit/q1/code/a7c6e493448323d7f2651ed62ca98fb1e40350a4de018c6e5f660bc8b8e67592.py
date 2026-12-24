import torch
import torch.nn as nn
import triton
import triton.language as tl


# Per-column std/div. x has shape (M, K) row-major; reduce over dim 0 (M rows).
# Each program owns one column j: loads the (strided) column, computes
# mean and variance (with a Python-supplied Bessel correction factor CORR),
# std = sqrt(var), then divides. Single-tile load of the whole reduction axis.
@triton.jit
def _std_div_kernel(X, Y, M, K, CORR, BLOCK_SIZE: tl.constexpr):
    j = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < M
    # element (m, j) at m*K + j
    ptrs = X + offs * K + j
    x = tl.load(ptrs, mask=mask, other=0.0)

    mean = tl.sum(x, axis=0) / M
    diff = x - mean
    var = tl.sum(diff * diff, axis=0) / M
    var = var * CORR
    std = tl.sqrt(var)

    y = x / std
    tl.store(Y + offs * K + j, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim, unbiased):
        super().__init__()
        self.dim = dim
        self.unbiased = unbiased

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)

        if self.dim == 0:
            M = int(x.shape[0])
            K = int(x.shape[1])
            x_work = x
            transposed = False
        else:
            x_work = x.t().contiguous()
            M = int(x_work.shape[0])
            K = int(x_work.shape[1])
            transposed = True

        if self.unbiased and M > 1:
            corr = float(M) / float(M - 1)
        else:
            corr = 1.0

        BLOCK_SIZE = triton.next_power_of_2(max(M, 1))
        grid = (K,)
        _std_div_kernel[grid](
            x_work, out, M, K, corr,
            BLOCK_SIZE=BLOCK_SIZE,
        )

        if transposed:
            out = out.t()
        return out
