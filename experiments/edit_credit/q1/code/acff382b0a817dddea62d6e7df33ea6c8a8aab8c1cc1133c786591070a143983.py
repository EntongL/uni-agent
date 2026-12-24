import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _reshape_nansum_kernel(X, OUT, NROW, NCOL, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    acc = tl.zeros((BLOCK_SIZE,), dtype=X.dtype.element_ty)
    base = X + pid * NCOL
    for start in tl.range(0, NCOL, BLOCK_SIZE):
        idx = start + offs
        m = idx < NCOL
        val = tl.load(base + idx, mask=m, other=0.0)
        vint = val.to(tl.int32, bitcast=True)
        is_nan = (vint & 0x7FFFFFFF) > 0x7F800000
        val = tl.where(is_nan, 0.0, val)
        acc += val
    total = tl.sum(acc, axis=0)
    tl.store(OUT + pid, total)


class ModelNew(nn.Module):
    def __init__(self, new_shape):
        super().__init__()
        self.new_shape = new_shape

    def forward(self, x):
        ns = self.new_shape
        x = x.reshape(ns)
        nd = x.dim()
        if nd == 1:
            x = x.reshape(1, -1)
            out = torch.empty((1,), dtype=x.dtype, device=x.device)
            n_rows, n_cols = 1, x.shape[1]
        else:
            n_rows, n_cols = x.shape[0], x.shape[1]
            x = x.reshape(n_rows, n_cols)
            out = torch.empty((n_rows,), dtype=x.dtype, device=x.device)
        BLOCK_SIZE = triton.next_power_of_2(n_cols)
        _reshape_nansum_kernel[(n_rows,)](x, out, n_rows, n_cols, BLOCK_SIZE=BLOCK_SIZE)
        if nd == 1:
            out = out.reshape(())
        return out
