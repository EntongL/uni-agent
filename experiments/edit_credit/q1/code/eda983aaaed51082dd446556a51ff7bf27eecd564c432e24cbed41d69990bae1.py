import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _acos_log_softmax_kernel(x_ptr, out_ptr, n_cols, stride_row,
                             BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < n_cols
    x = tl.load(x_ptr + row * stride_row + offs, mask=mask)
    # acos(x) via Newton iteration on cos: y_{k+1} = y_k + (x - cos(y_k))/sin(y_k)
    xc = tl.minimum(tl.maximum(x, -1.0), 1.0)
    # initial guess in [0, pi]
    y = tl.where(xc > 0.0,
                 0.5 * (1.5707963267948966 - (xc - 1.0)),
                 0.5 * (1.5707963267948966 + (xc + 1.0)))
    for _ in range(10):
        cy = tl.cos(y)
        sy = tl.sin(y)
        y = y + (xc - cy) / tl.maximum(tl.abs(sy), 1e-12)
    a = y
    a = tl.where(mask, a, float('-inf'))
    amax = tl.max(a, axis=0)
    e = tl.exp(a - amax)
    e = tl.where(mask, e, 0.0)
    s = tl.sum(e, axis=0)
    out = tl.log(e / s)
    tl.store(out_ptr + row * stride_row + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        if self.dim == 1:
            n_rows, n_cols = x.shape
            BLOCK = triton.next_power_of_2(n_cols)
            _acos_log_softmax_kernel[(n_rows,)](
                x, out, n_cols, n_cols, BLOCK=BLOCK,
            )
        else:
            n_cols, n_rows = x.shape
            BLOCK = triton.next_power_of_2(n_rows)
            _acos_log_softmax_kernel[(n_cols,)](
                x, out, n_rows, n_rows, BLOCK=BLOCK,
            )
        return out
