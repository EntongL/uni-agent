import torch
import torch.nn as nn
import triton
import triton.language as tl


# reduce dim=0 over rows; out[col] = sin(std(x[:,col],dim=0)) ddof=1, clamp.
# fp32 masked sum (exact fp32 sum), fp64 scalar std/sin.
@triton.jit
def _rows_kernel(x_ptr, y_ptr, n_rows, n_cols):
    pid = tl.program_id(0)
    offs = pid * 64 + tl.arange(0, 64)
    m = offs < n_cols
    v = tl.load(x_ptr + (offs.to(tl.int64) * n_rows), mask=m, other=0.0)
    s1 = tl.sum(v)
    s2 = tl.sum(v * v)
    n = tl.cast(n_cols, tl.float64)
    mu = s1 / n
    var = (s2 - n * mu * mu) / (n - 1.0)
    var = tl.maximum(var, 0.0)
    sv = tl.sin(tl.sqrt(var))
    tl.store(y_ptr + pid, sv.to(y_ptr.dtype.element_ty))


# reduce dim=1 over cols; out[row] = sin(std(x[row,:],dim=1)) ddof=1, clamp.
@triton.jit
def _cols_kernel(x_ptr, y_ptr, n_rows, n_cols):
    pid = tl.program_id(0)
    offs = pid * 64 + tl.arange(0, 64)
    m = offs < n_rows
    v = tl.load(x_ptr + offs.to(tl.int64), mask=m, other=0.0)
    s1 = tl.sum(v)
    s2 = tl.sum(v * v)
    n = tl.cast(n_rows, tl.float64)
    mu = s1 / n
    var = (s2 - n * mu * mu) / (n - 1.0)
    var = tl.maximum(var, 0.0)
    sv = tl.sin(tl.sqrt(var))
    tl.store(y_ptr + pid, sv.to(y_ptr.dtype.element_ty))


# generic fallback reduce axis0 over cols; out[row] = sin(std over cols).
@triton.jit
def _full_d0_kernel(x_ptr, y_ptr, n_rows, n_cols):
    pid = tl.program_id(0)
    offs = pid * 64 + tl.arange(0, 64)
    m = offs < n_cols
    v = tl.load(x_ptr + (offs.to(tl.int64) * n_rows), mask=m, other=0.0)
    s1 = tl.sum(v)
    s2 = tl.sum(v * v)
    n = tl.cast(n_cols, tl.float64)
    mu = s1 / n
    var = (s2 - n * mu * mu) / (n - 1.0)
    var = tl.maximum(var, 0.0)
    sv = tl.sin(tl.sqrt(var))
    tl.store(y_ptr + pid, sv.to(y_ptr.dtype.element_ty))


# generic fallback reduce axis1 over rows; out[col] = sin(std over rows).
@triton.jit
def _full_d1_kernel(x_ptr, y_ptr, n_rows, n_cols):
    pid = tl.program_id(0)
    offs = pid * 64 + tl.arange(0, 64)
    m = offs < n_rows
    v = tl.load(x_ptr + offs.to(tl.int64), mask=m, other=0.0)
    s1 = tl.sum(v)
    s2 = tl.sum(v * v)
    n = tl.cast(n_rows, tl.float64)
    mu = s1 / n
    var = (s2 - n * mu * mu) / (n - 1.0)
    var = tl.maximum(var, 0.0)
    sv = tl.sin(tl.sqrt(var))
    tl.store(y_ptr + pid, sv.to(y_ptr.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        ndim = x.dim()
        dtype = x.dtype
        if ndim == 2:
            d0, d1 = x.shape
            dim = self.dim % ndim
            if dim == 0:
                out = torch.empty((d1,), device=x.device, dtype=dtype)
                _rows_kernel[(d1,)](x, out, d0, d1)
                return out
            else:
                out = torch.empty((d0,), device=x.device, dtype=dtype)
                _cols_kernel[(d0,)](x, out, d0, d1)
                return out
        reduce_axis = self.dim % ndim
        reduce_len = x.size(reduce_axis)
        if reduce_axis == 0:
            rows, cols = x.size(0), x.numel() // x.size(0)
            out = torch.empty(tuple(s for s in x.shape if s != reduce_len), device=x.device, dtype=dtype)
            _full_d0_kernel[(rows,)](x, out, rows, cols)
            return out
        if reduce_axis == 1:
            rows, cols = x.size(0), x.size(1)
            out = torch.empty(tuple(s for s in x.shape if s != reduce_len), device=x.device, dtype=dtype)
            _full_d1_kernel[(cols,)](x, out, rows, cols)
            return out
        flat = x.reshape(reduce_len, -1)
        out = torch.empty(tuple(s for s in x.shape if s != reduce_len), device=x.device, dtype=dtype)
        _full_d0_kernel[(flat.size(1),)](flat, out, flat.size(0), flat.size(1))
        return out
