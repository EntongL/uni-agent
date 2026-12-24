import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _f32c(x):
    # promote any python scalar to an f32 scalar tensor-compatible constant
    return tl.cast(x, tl.float32)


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

    # f32 scalar constants (never let a raw python float touch a tensor op)
    ONE = _f32c(1)
    ZERO = _f32c(0)
    TINY = _f32c(1e-30)

    base = x_ptr + row * dim_size
    xacc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    xv = tl.load(base + offs, mask=mask, other=ZERO).to(tl.float32)
    xf = tl.where(mask, xv, ONE)
    xf = tl.maximum(xf, TINY)

    yv = tl.log2(xf).to(tl.float32)
    yv = tl.where(mask, yv, tl.full((BLOCK_SIZE,), -1e30, tl.float32))

    m = tl.max(yv, 0)
    shifted = yv - m
    e = tl.exp(shifted).to(tl.float32)
    e = tl.where(mask, e, xacc)
    s = tl.sum(e, 0)
    s = tl.maximum(s, TINY)
    lse = (m + tl.log(s)).to(tl.float32)

    rv = (yv - lse).to(tl.float32)
    rv = tl.where(mask, rv, xacc)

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
