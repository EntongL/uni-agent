import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _rep_ilv_cumsum_kernel(X, Y,
                           R,
                           S, R2,
                           BLOCK_N: tl.constexpr):
    m = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < R2

    src = offs // R
    xv = tl.load(X + m * S + src, mask=mask)

    if m == 0:
        y = tl.cumsum(xv, axis=0)
    else:
        prev = tl.load(Y + (m - 1) * R2 + offs, mask=mask)
        carry = tl.sum(tl.where(mask, prev, 0.0), axis=0)
        y = tl.cumsum(xv, axis=0) + carry

    tl.store(Y + m * R2 + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, repeats, cumulative_dims, cumul_exclusive, input_shape):
        super().__init__()
        self.repeats = repeats
        self.cumulative_dims = cumulative_dims
        self.cumul_exclusive = cumul_exclusive
        self.input_shape = input_shape

    def forward(self, x):
        M, N = x.shape
        R = self.repeats
        N2 = N * R
        x = x.contiguous()
        y = torch.empty((M, N2), device=x.device, dtype=x.dtype)

        BLOCK_N = triton.next_power_of_2(N2)
        _rep_ilv_cumsum_kernel[(M,)](
            x, y,
            R, N, N2,
            BLOCK_N=BLOCK_N,
        )
        return y
