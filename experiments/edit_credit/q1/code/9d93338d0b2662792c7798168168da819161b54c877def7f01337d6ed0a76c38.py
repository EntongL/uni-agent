import torch
import torch.nn as nn
import triton
import triton.language as tl


# torch.meshgrid([x, y]) + SiLU(grid_x) + SiLU(grid_y), computed in Triton.
# For 1-D x (size_x) and y (size_y) the result has shape (size_y, size_x) with
# out[r, c] = silu(x[c]) + silu(y[r]).  SiLU(x) = x * sigmoid(x) = x / (1 + exp(-x)).
# forward also tolerates a single list/tuple [x, y] (e.g. a wrapped *args shim).


@triton.jit
def _k11(x_ptr, y_ptr, out_ptr, X, Y,
         BM: tl.constexpr, BN: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)   # row -> index into y
    offs_n = pid_n * BN + tl.arange(0, BN)   # col -> index into x
    row_ok = offs_m < Y
    col_ok = offs_n < X
    xv = tl.load(x_ptr + offs_n, mask=col_ok, other=0.0)
    yv = tl.load(y_ptr + offs_m, mask=row_ok, other=0.0)
    val = (xv * tl.sigmoid(xv))[None, :] + (yv * tl.sigmoid(yv))[:, None]
    tl.store(out_ptr + offs_m[:, None] * X + offs_n[None, :], val,
             mask=row_ok[:, None] & col_ok[None, :])


class ModelNew(nn.Module):
    def __init__(self, size_x, size_y):
        super().__init__()
        self.size_x = size_x
        self.size_y = size_y

    def forward(self, x, y=None):
        if y is None and isinstance(x, (list, tuple)) and len(x) >= 2:
            x, y = x[0], x[1]
        x = x.contiguous()
        y = y.contiguous()
        X = x.shape[0]
        Y = y.shape[0]
        out = torch.empty((Y, X), dtype=x.dtype, device=x.device)
        _k11[(triton.cdiv(Y, 64), triton.cdiv(X, 64))](x, y, out, X, Y, BM=64, BN=64)
        return out
