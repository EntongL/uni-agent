import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _std_sin_rows(x_ptr, y_ptr, n_rows, n_cols):
    # reduce over axis0 (rows); out[col] = sin(std(x[:, col], dim=0))  (ddof=1, clamp>=0)
    # fp32 masked sums (masked+else-out => exact fp32 column sum, no scalar-compare);
    # fp64 scalar std/sin only (scalar f64 is reduction-independent => BiSheng-safe).
    pid = tl.program_id(0)
    offs = pid * 64 + tl.arange(0, 64)
    m = offs < n_cols
    ptr = x_ptr + (offs.to(tl.int64) * n_rows)
    s1 = tl.sum(tl.load(ptr, mask=m, other=0.0))
    s2 = tl.sum(tl.load(ptr, mask=m, other=0.0) * tl.load(ptr, mask=m, other=0.0))
    n = tl.cast(n_cols, tl.float64)
    mu = s1 / n
    var = (s2 - n * mu * mu) / (n - 1.0)
    sv = tl.sin(tl.sqrt(tl.maximum(var, 0.0)))
    tl.store(y_ptr + pid, sv.to(y_ptr.dtype.element_ty))


@triton.jit
def _std_sin_cols(x_ptr, y_ptr, n_rows, n_cols):
    # reduce over axis1 (cols); out[row] = sin(std(x[row, :], dim=1))  (ddof=1, clamp>=0)
    pid = tl.program_id(0)
    offs = pid * 64 + tl.arange(0, 64)
    m = offs < n_rows
    ptr = x_ptr + offs.to(tl.int64)
    s1 = tl.sum(tl.load(ptr, mask=m, other=0.0))
    s2 = tl.sum(tl.load(ptr, mask=m, other=0.0) * tl.load(ptr, mask=m, other=0.0))
    n = tl.cast(n_rows, tl.float64)
    mu = s1 / n
    var = (s2 - n * mu * mu) / (n - 1.0)
    sv = tl.sin(tl.sqrt(tl.maximum(var, 0.0)))
    tl.store(y_ptr + pid, sv.to(y_ptr.dtype.element_ty))


@triton.jit
def _std_sin_d0flat(x_ptr, y_ptr, M, N):
    # flat[M,N] reduce over axis1 (N) => out[m] = sin(std(flat[m,:]))  (ddof=1, clamp>=0)
    pid = tl.program_id(0)
    offs = pid * 64 + tl.arange(0, 64)
    m = offs < N
    ptr = x_ptr + (pid * N + tl.arange(0, 64)).to(tl.int64)
    s1 = tl.sum(tl.load(ptr, mask=m, other=0.0))
    s2 = tl.sum(tl.load(ptr, mask=m, other=0.0) * tl.load(ptr, mask=m, other=0.0))
    n = tl.cast(N, tl.float64)
    mu = s1 / n
    var = (s2 - n * mu * mu) / (n - 1.0)
    sv = tl.sin(tl.sqrt(tl.maximum(var, 0.0)))
    tl.store(y_ptr + pid, sv.to(y_ptr.dtype.element_ty))


@triton.jit
def _std_sin_d1flat(x_ptr, y_ptr, M, N):
    # flat[M,N] reduce over axis0 (M) => out[n] = sin(std(flat[:,n]))  (ddof=1, clamp>=0)
    pid = tl.program_id(0)
    offs = pid * 64 + tl.arange(0, 64)
    m = offs < N
    ptr = x_ptr + offs.to(tl.int64)
    s1 = tl.sum(tl.load(ptr, mask=m, other=0.0))
    s2 = tl.sum(tl.load(ptr, mask=m, other=0.0) * tl.load(ptr, mask=m, other=0.0))
    n = tl.cast(M, tl.float64)
    mu = s1 / n
    var = (s2 - n * mu * mu) / (n - 1.0)
    sv = tl.sin(tl.sqrt(tl.maximum(var, 0.0)))
    tl.store(y_ptr + pid, sv.to(y_ptr.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        ndim = x.dim()
        dtype = x.dtype
        dev = x.device
        dim = self.dim % ndim
        reduce_len = x.size(dim)
        out_shape = tuple(s for i, s in enumerate(x.shape) if i != dim)
        out = torch.empty(out_shape, device=dev, dtype=dtype)
        if ndim == 2:
            if dim == 0:
                _std_sin_rows[(x.shape[1],)](x, out, x.shape[0], x.shape[1])
            else:
                _std_sin_cols[(x.shape[0],)](x, out, x.shape[0], x.shape[1])
            return out
        if dim == 0:
            N = reduce_len
            M = x.numel() // N
            f = x.reshape(M, N)
            _std_sin_d1flat[(N,)](f, out, M, N)
        elif dim == 1:
            M = x.shape[0]
            N = reduce_len
            f = x.reshape(M, N)
            _std_sin_d0flat[(M,)](f, out, M, N)
        else:
            M = x.numel() // reduce_len
            f = x.reshape(M, reduce_len)
            _std_sin_d0flat[(M,)](f, out, M, reduce_len)
        return out
