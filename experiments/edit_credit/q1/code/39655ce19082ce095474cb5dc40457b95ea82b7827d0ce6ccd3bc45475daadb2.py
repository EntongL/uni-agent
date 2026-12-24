import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---- std(dim=0) over rows, reduce axis0; out[col] = sin(std(x[:, col])) (ddof=1) ----
@triton.jit
def _std_sin_rows_kernel(x_ptr, y_ptr, n_rows, n_cols):
    pid = tl.program_id(0)
    cols = pid + tl.arange(0, 64)
    cols = tl.where(cols < n_cols, cols, 0)
    row_base = cols * n_rows
    offs_i = tl.arange(0, 128)
    ptrs = x_ptr + (row_base[None, :] + offs_i[:, None]).to(tl.int64)
    vals = tl.load(ptrs).to(tl.float64)
    s1 = tl.sum(vals)
    s2 = tl.sum(vals * vals)
    n = tl.cast(n_rows, tl.float64)
    mu = s1 / n
    var = (s2 - n * mu * mu) / (n - 1.0)
    var = tl.maximum(var, 0.0)
    stdv = tl.sqrt(var)
    sv = tl.sin(stdv)
    tl.store(y_ptr + pid, sv.to(y_ptr.dtype.element_ty))


# ---- std(dim=1) over cols, reduce axis1; out[row] = sin(std(x[row, :])) (ddof=1) ----
@triton.jit
def _std_sin_cols_kernel(x_ptr, y_ptr, n_rows, n_cols):
    pid = tl.program_id(0)
    offs_c = pid * 64 + tl.arange(0, 64)
    ptrs = x_ptr + (offs_c.to(tl.int64) * n_cols)
    vals = tl.load(ptrs).to(tl.float64)
    s1 = tl.sum(vals)
    s2 = tl.sum(vals * vals)
    n = tl.cast(n_cols, tl.float64)
    mu = s1 / n
    var = (s2 - n * mu * mu) / (n - 1.0)
    var = tl.maximum(var, 0.0)
    stdv = tl.sqrt(var)
    sv = tl.sin(stdv)
    tl.store(y_ptr + pid, sv.to(y_ptr.dtype.element_ty))


# ---- generic fallback, reduce axis0 (rows); out[col]=sin(std(x[:,col])), cols BLK64 ----
@triton.jit
def _std_sin_full_d0_kernel(x_ptr, y_ptr, n_rows, n_cols):
    pid = tl.program_id(0)
    offs_j = pid * 64 + tl.arange(0, 64)
    m_j = offs_j < n_cols
    offs_i = tl.arange(0, 64)
    m_i = offs_i < n_rows
    ptrs = x_ptr + (offs_i.to(tl.int64) * n_cols + offs_j[None, :])
    v = tl.load(ptrs, mask=m_i[:, None] & m_j[None, :], other=0.0).to(tl.float64)
    s1 = tl.sum(v)
    s2 = tl.sum(v * v)
    nn = tl.cast(n_rows, tl.float64)
    mu = s1 / nn
    var = (s2 - nn * mu * mu) / (nn - 1.0)
    var = tl.maximum(var, 0.0)
    sv = tl.sin(tl.sqrt(var))
    tl.store(y_ptr + pid, sv.to(y_ptr.dtype.element_ty))


# ---- generic fallback, reduce axis1 (cols); out[row]=sin(std(x[row,:])), rows BLK64 ----
@triton.jit
def _std_sin_full_d1_kernel(x_ptr, y_ptr, n_rows, n_cols):
    pid = tl.program_id(0)
    offs_i = pid * 64 + tl.arange(0, 64)
    m_i = offs_i < n_rows
    offs_j = tl.arange(0, 64)
    m_j = offs_j < n_cols
    ptrs = x_ptr + (offs_i.to(tl.int64) * n_cols + offs_j[None, :])
    v = tl.load(ptrs, mask=m_i[:, None] & m_j[None, :], other=0.0).to(tl.float64)
    s1 = tl.sum(v)
    s2 = tl.sum(v * v)
    nn = tl.cast(n_cols, tl.float64)
    mu = s1 / nn
    var = (s2 - nn * mu * mu) / (nn - 1.0)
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
                _std_sin_rows_kernel[(d1,)](x, out, d0, d1)
                return out
            else:
                out = torch.empty((d0,), device=x.device, dtype=dtype)
                _std_sin_cols_kernel[(d0,)](x, out, d0, d1)
                return out
        reduce_axis = self.dim % ndim
        reduce_len = x.size(reduce_axis)
        if reduce_axis == 0:
            rows, cols = x.size(0), x.numel() // x.size(0)
            out = torch.empty(tuple(s for s in x.shape if s != reduce_len), device=x.device, dtype=dtype)
            _std_sin_full_d0_kernel[(cols,)](x, out, rows, cols)
            return out
        elif reduce_axis == 1:
            rows, cols = x.size(0), x.size(1)
            out = torch.empty(tuple(s for s in x.shape if s != reduce_len), device=x.device, dtype=dtype)
            _std_sin_full_d1_kernel[(rows,)](x, out, rows, cols)
            return out
        flat = x.reshape(-1, reduce_len)
        rows2 = flat.size(0)
        out = torch.empty(tuple(s for s in x.shape if s != reduce_len), device=x.device, dtype=dtype)
        _std_sin_full_d1_kernel[(rows2,)](flat, out, rows2, reduce_len)
        return out
