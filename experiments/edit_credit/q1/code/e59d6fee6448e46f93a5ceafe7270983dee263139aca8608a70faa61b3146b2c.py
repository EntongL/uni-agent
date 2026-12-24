import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flatten_cosine_rows_kernel(
    X1, X2,
    C, OUT,
    BLOCK_SIZE: tl.constexpr,
):
    r = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_SIZE).to(tl.int64)
    base1 = X1 + r * C
    base2 = X2 + r * C
    sum1 = tl.zeros((), dtype=X1.dtype.element_ty)
    sum2 = tl.zeros((), dtype=X1.dtype.element_ty)
    dot = tl.zeros((), dtype=X1.dtype.element_ty)
    for start in tl.range(0, C, BLOCK_SIZE):
        idx = start + offs
        m = idx < C
        a = tl.load(base1 + idx, mask=m, other=0.0)
        b = tl.load(base2 + idx, mask=m, other=0.0)
        sum1 += tl.sum(a * a, 0)
        sum2 += tl.sum(b * b, 0)
        dot += tl.sum(a * b, 0)
    denom = tl.sqrt(sum1) * tl.sqrt(sum2)
    denom = tl.where(denom > 0.0, denom, 1.0)
    tl.store(OUT + r, dot / denom)


def _flatten_rows(x, start, end, ndim):
    """Per-row contiguous flatten over dims [start, end] (== end==ndim-1),
    preserving torch.flatten semantics."""
    if start == 0 and end == ndim - 1:
        return x.reshape(x.shape[0], -1)
    if end == ndim - 1:
        s = list(x.shape)
        head = s[:start]
        inner = 1
        for d in s[start:end + 1]:
            inner *= d
        return x.reshape(head + [inner])
    # middle flatten: torch.flatten moves inner dims to the back then folds
    perm = list(range(start, end + 1)) + list(range(end + 1, ndim)) + list(range(0, start))
    return x.permute(perm).reshape(x.shape[:start] + (-1,) + x.shape[end + 1:])


class ModelNew(nn.Module):
    def __init__(self, flatten_start_dim, flatten_end_dim):
        super().__init__()
        self.flatten_start_dim = flatten_start_dim
        self.flatten_end_dim = flatten_end_dim

    def forward(self, x1, x2):
        ndim = x1.dim()
        start = self.flatten_start_dim
        if start < 0:
            start += ndim
        end = self.flatten_end_dim
        if end < 0:
            end += ndim
        start = max(start, 0)
        end = min(end, ndim - 1)
        cos_dim = ndim - 1

        x1c = x1.contiguous()
        x2c = x2.contiguous()
        dtype = x1c.dtype
        device = x1c.device

        if cos_dim == 0:
            # whole tensor is a single vector -> 1-element output
            a = x1c.reshape(-1)
            b = x2c.reshape(-1)
            num = (a * b).sum()
            den = torch.sqrt((a * a).sum()) * torch.sqrt((b * b).sum())
            den = torch.where(den > 0, den, torch.ones_like(den))
            return (num / den).reshape(1)

        if cos_dim == end:
            # cosine dim == flattened trailing dims: rows are contiguous
            R = 1
            for d in x1c.shape[:start]:
                R *= d
            C = 1
            for d in x1c.shape[start:end + 1]:
                C *= d
            x1r = x1c.reshape(R, C)
            x2r = x2c.reshape(R, C)
            out = torch.empty((R,), device=device, dtype=dtype)
            _flatten_cosine_rows_kernel[(R,)](x1r, x2r, C, out, BLOCK_SIZE=1024)
            return out

        # generic fallback (rare): materialize flattened rows then one pass
        x1r = _flatten_rows(x1c, start, end, ndim)
        x2r = _flatten_rows(x2c, start, end, ndim)
        R = x1r.shape[0]
        C = x1r.shape[-1]
        x1r = x1r.reshape(R, C)
        x2r = x2r.reshape(R, C)
        out = torch.empty((R,), device=device, dtype=dtype)
        _flatten_cosine_rows_kernel[(R,)](x1r, x2r, C, out, BLOCK_SIZE=1024)
        return out
