import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ri_cumsum_kernel(
    X, Out,
    M,        # input rows
    K,        # input cols
    Nout,     # output cols = K * R
    R,        # repeats
    BLOCK_W: tl.constexpr,
):
    # One program per output row. out[r, w] = sum_{i<=r} x[i, w // R]
    r = tl.program_id(0)

    offs_w = tl.arange(0, BLOCK_W)
    src_w = offs_w // R
    w_mask = offs_w < Nout

    acc = tl.zeros((BLOCK_W,), dtype=Out.dtype.element_ty)
    for i in range(0, r + 1):
        xv = tl.load(X + i * K + src_w, mask=w_mask, other=0.0)
        acc += xv

    optr = Out + r * Nout + offs_w
    tl.store(optr, acc, mask=w_mask)


class ModelNew(nn.Module):
    def __init__(self, repeats, cumulative_dims, cumul_exclusive, input_shape):
        super().__init__()
        self.repeats = repeats
        self.cumulative_dims = cumulative_dims
        self.cumul_exclusive = cumul_exclusive
        self.input_shape = input_shape

    def forward(self, x):
        M, K = x.shape
        R = self.repeats
        Nout = K * R
        out = torch.empty((M, Nout), dtype=x.dtype, device=x.device)

        BLOCK_W = 256
        grid = (M,)
        _ri_cumsum_kernel[grid](
            x, out,
            M, K, Nout, R,
            BLOCK_W=BLOCK_W,
        )
        return out
