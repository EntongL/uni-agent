import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cosine_rows_kernel(
    X1, X2,
    R, C,
    OUT,
    BLOCK_SIZE: tl.constexpr,
):
    r = tl.program_id(0).to(tl.int64)
    offs_c = tl.arange(0, BLOCK_SIZE).to(tl.int64)
    base1 = X1 + r * C
    base2 = X2 + r * C
    sum1 = tl.zeros((), dtype=X1.dtype.element_ty)
    sum2 = tl.zeros((), dtype=X1.dtype.element_ty)
    dot = tl.zeros((), dtype=X1.dtype.element_ty)
    for start in tl.range(0, C, BLOCK_SIZE):
        idx = start + offs_c
        mask = idx < C
        a = tl.load(base1 + idx, mask=mask, other=0.0)
        b = tl.load(base2 + idx, mask=mask, other=0.0)
        sum1 += tl.sum(a * a, 0)
        sum2 += tl.sum(b * b, 0)
        dot += tl.sum(a * b, 0)
    denom = tl.sqrt(sum1) * tl.sqrt(sum2)
    denom = tl.where(denom > 0.0, denom, 1.0)
    tl.store(OUT + r, dot / denom)


class ModelNew(nn.Module):
    def __init__(self, flatten_start_dim, flatten_end_dim):
        super().__init__()
        self.flatten_start_dim = flatten_start_dim
        self.flatten_end_dim = flatten_end_dim

    def forward(self, x1, x2):
        orig_shape = x1.shape
        ndim = x1.dim()
        start = self.flatten_start_dim
        if start < 0:
            start += ndim
        end = self.flatten_end_dim
        if end < 0:
            end += ndim
        start = max(start, 0)
        end = min(end, ndim - 1)

        # R = product of dims [0, start), C = product of dims [start, end+1)
        R = 1
        for i in range(start):
            R *= orig_shape[i]
        C = 1
        for i in range(start, end + 1):
            C *= orig_shape[i]

        # cosine_similarity default dim = 1, which after flatten(1,-1) == ndim-1
        cos_dim = ndim - 1

        if cos_dim == 0:
            # whole tensor is one vector -> scalar
            a = x1.contiguous().view(-1)
            b = x2.contiguous().view(-1)
            num = (a * b).sum()
            den = torch.sqrt((a * a).sum()) * torch.sqrt((b * b).sum())
            den = torch.where(den > 0, den, torch.ones_like(den))
            return (num / den).view(1)

        if cos_dim == ndim - 1:
            # last dim is the cosine dim: per row over trailing C
            x1c = x1.contiguous()
            x2c = x2.contiguous()
            out = torch.empty((R,), device=x1.device, dtype=x1.dtype)
            _cosine_rows_kernel[(R,)](x1c, x2c, R, C, out, BLOCK_SIZE=1024)
            return out

        # general: build (R, C) rows, each row is a flattened cos_dim vector
        x1r = x1.contiguous().reshape(-1, C)
        x2r = x2.contiguous().reshape(-1, C)
        out = torch.empty((x1r.shape[0],), device=x1.device, dtype=x1.dtype)
        _cosine_rows_kernel[(x1r.shape[0],)](x1r, x2r, R, C, out, BLOCK_SIZE=1024)
        return out
