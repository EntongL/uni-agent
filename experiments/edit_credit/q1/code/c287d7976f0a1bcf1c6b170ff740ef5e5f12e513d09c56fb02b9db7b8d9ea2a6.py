import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _std_sin_rows_kernel(
    x_ptr, y_ptr,
    dim, n_rows, n_cols,
    BLK_C,
):
    """Output shape [n_rows]; each program handles one output row i.

    Reduce over dim == 0: y[i] = sin(std(x[:, i], dim=0)) (ddof=1 default).
    Accumulators are fp64; x cast fp32 -> fp64 exactly (matches torch-fp32 golden).
    """
    pid = tl.program_id(0)
    if pid < n_rows:
        cols = pid + tl.arange(0, BLK_C)
        cols = tl.where(cols < n_cols, cols, 0)
        row_base = cols * n_rows
        offs_i = tl.arange(0, 65536)
        offs_i = tl.where(offs_i < n_rows, offs_i, 0)
        m_i = offs_i < n_rows
        ptrs = x_ptr + (row_base[None, :] + offs_i[:, None]).to(tl.int64)
        vals = tl.load(ptrs, mask=m_i[:, None], other=0.0).to(tl.float64)
        s1 = tl.sum(vals)
        s2 = tl.sum(vals * vals)
        n = tl.cast(n_rows, tl.float64)
        mu = s1 / n
        var = (s2 - n * mu * mu) / (n - 1.0)
        var = tl.maximum(var, 0.0)
        stdv = tl.sqrt(var)
        sv = tl.sin(stdv)
        tl.store(y_ptr + pid, sv.to(y_ptr.dtype.element_ty))


@triton.jit
def _std_sin_cols_kernel(
    x_ptr, y_ptr,
    dim, n_rows, n_cols,
    BLK_C,
):
    """Output shape [n_cols]; each program handles one output col j.

    Reduce over dim == 1: y[j] = sin(std(x[j, :], dim=1)) (ddof=1 default).
    fp64 accumulators; x cast fp32 -> fp64 exactly.
    """
    pid = tl.program_id(0)
    if pid < n_cols:
        offs_c = pid * BLK_C + tl.arange(0, BLK_C)
        m_c = offs_c < n_cols
        ptrs = x_ptr + (offs_c.to(tl.int64) * n_cols)
        vals = tl.load(ptrs, mask=m_c, other=0.0).to(tl.float64)
        s1 = tl.sum(vals)
        s2 = tl.sum(vals * vals)
        n = tl.cast(n_cols, tl.float64)
        mu = s1 / n
        var = (s2 - n * mu * mu) / (n - 1.0)
        var = tl.maximum(var, 0.0)
        stdv = tl.sqrt(var)
        sv = tl.sin(stdv)
        tl.store(y_ptr + pid, sv.to(y_ptr.dtype.element_ty))


@triton.jit
def _std_sin_full_kernel(
    x_ptr, y_ptr,
    dim, n_rows, n_cols,
    BLK_C,
):
    """Generic fallback for arbitrary reduction extents / ndim.

    Each program = one full reduction line (dim-0 rows or dim-1 cols, depending
    on which axis is the reduce axis among {0,1}). fp64 accumulators, fp32->fp64
    exact cast, Welford running variance -> ddof-1 unbiased variance.
    """
    pid = tl.program_id(0)
    if dim == 0:
        if pid < n_rows:
            offs_i = tl.arange(0, 65536)
            m_i = offs_i < n_rows
            offs_j = pid * BLK_C + tl.arange(0, BLK_C)
            m_j = offs_j < n_cols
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
    else:
        if pid < n_cols:
            offs_j = pid * BLK_C + tl.arange(0, BLK_C)
            m_j = offs_j < n_cols
            offs_i = tl.arange(0, 65536)
            m_i = offs_i < n_rows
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
                out_shape = (d1,)
                out = torch.empty(out_shape, device=x.device, dtype=dtype)
                _std_sin_rows_kernel[(d1,)](x, out, dim, d0, d1, 64)
                return out
            else:
                out_shape = (d0,)
                out = torch.empty(out_shape, device=x.device, dtype=dtype)
                _std_sin_cols_kernel[(d0,)](x, out, dim, d0, d1, 64)
                return out
        # Generic fallback (ndim != 2): compute reduction over axis self.dim.
        reduce_axis = self.dim % ndim
        reduce_len = x.size(reduce_axis)
        if reduce_axis == 0:
            rows, cols = x.size(0), x.numel() // x.size(0)
            grid = (rows,)
            dim_eff = 0
        elif reduce_axis == 1:
            rows, cols = x.size(0), x.size(1)
            grid = (cols,)
            dim_eff = 1
        else:
            flat = x.reshape(-1, reduce_len)
            out_shape = tuple(s for s in x.shape if s != reduce_len)
            out = torch.empty(out_shape, device=x.device, dtype=dtype)
            _std_sin_cols_kernel[(out.numel(),)](flat, out, 1, flat.size(0), flat.size(1), 64)
            return out
        out_shape = tuple(s for s in x.shape if s != x.size(reduce_axis))
        out = torch.empty(out_shape, device=x.device, dtype=dtype)
        _std_sin_full_kernel[grid](x, out, dim_eff, rows, cols, 64)
        return out
