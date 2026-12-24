import torch
import torch.nn as nn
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
    xv = tl.load(base + offs, mask=mask, other=0.0).to(tl.float32)

    NEG = tl.cast(-1e30, tl.float32)

    # y = log2(x); masked lanes -> NEG so they do not disturb reductions
    xf = tl.where(mask, xv, 1.0)
    yv = tl.log2(tl.maximum(xf, 1e-38)).to(tl.float32)
    yv = tl.where(mask, yv, NEG)

    m = tl.max(yv, 0)
    shifted = yv - m
    e = tl.exp(shifted).to(tl.float32)
    e = tl.where(mask, e, 0.0)
    s = tl.sum(e, 0)
    lse = (m + tl.log(tl.maximum(s, 1e-38))).to(tl.float32)

    rv = (yv - lse).to(tl.float32)
    rv = tl.where(mask, rv, 0.0)

    obase = res_ptr + row * dim_size
    tl.store(obase + offs, rv.to(res_ptr.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, dim):
        super().__init__()
        self.num_features = num_features
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        res = torch.empty_like(x)
        num_rows = x.shape[0]
        dim_size = self.num_features
        BLOCK_SIZE = triton.next_power_of_2(dim_size)
        _log2_log_softmax_kernel[(num_rows,)](
            x, res, num_rows, dim_size, BLOCK_SIZE=BLOCK_SIZE
        )
        return res
