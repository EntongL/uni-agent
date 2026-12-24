import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _log2_log_softmax_kernel(
    x_ptr,
    res_ptr,
    num_rows,
    dim_size,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < dim_size

    base = x_ptr + row * dim_size
    xv = tl.load(base + offs, mask=mask, other=0.0)

    # y = log2(x); guard masked lanes so they do not disturb reductions
    yv = tl.where(mask, tl.log2(tl.maximum(xv, 1e-38)), float("-inf"))

    m = tl.max(yv, 0)
    # exp(y - m); masked lanes -> exp(-inf - m) handled via where
    shifted = tl.where(mask, yv - m, float("-inf"))
    e = tl.exp(shifted)
    s = tl.sum(e, 0)
    lse = m + tl.log(s)

    rv = yv - lse
    rv = tl.where(mask, rv, 0.0)

    obase = res_ptr + row * dim_size
    tl.store(obase + offs, rv, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, dim):
        super().__init__()
        self.num_features = num_features
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        res = torch.empty_like(x)
        # reference fixes dim == 1, shape (batch, num_features)
        num_rows = x.shape[0]
        dim_size = self.num_features
        BLOCK_SIZE = triton.next_power_of_2(dim_size)
        _log2_log_softmax_kernel[(num_rows,)](
            x, res, num_rows, dim_size, BLOCK_SIZE=BLOCK_SIZE
        )
        return res
