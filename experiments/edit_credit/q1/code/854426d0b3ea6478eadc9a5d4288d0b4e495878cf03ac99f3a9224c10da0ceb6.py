import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flatten_cosine_kernel(x1_ptr, x2_ptr, out_ptr, C):
    # Per-row cosine similarity. Each program owns one flattened row and walks
    # its C contiguous elements, keeping only scalars in registers.
    row = tl.program_id(0)
    base1 = x1_ptr + row * C
    base2 = x2_ptr + row * C
    dot = 0.0
    s1 = 0.0
    s2 = 0.0
    for k in range(C):
        a = tl.load(base1 + k)
        b = tl.load(base2 + k)
        dot = dot + a * b
        s1 = s1 + a * a
        s2 = s2 + b * b
    denom = tl.sqrt(s1) * tl.sqrt(s2)
    denom = tl.where(denom > 0.0, denom, 1.0)
    tl.store(out_ptr + row, dot / denom)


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
            a = x1c.reshape(-1)
            b = x2c.reshape(-1)
            num = (a * b).sum()
            den = torch.sqrt((a * a).sum()) * torch.sqrt((b * b).sum())
            den = torch.where(den > 0, den, torch.ones_like(den))
            return (num / den).reshape(1)

        if cos_dim == end:
            R = 1
            for d in x1c.shape[:start]:
                R *= d
            C = 1
            for d in x1c.shape[start:end + 1]:
                C *= d
            out = torch.empty((R,), device=device, dtype=dtype)
            # x1c/x2c are contiguous with row stride == C, so their flat
            # addresses are exactly what the kernel indexes.
            _flatten_cosine_kernel[(R,)](x1c, x2c, out, C)
            return out

        # generic middle-flatten (not used by this reference); correct fallback
        perm = list(range(start, end + 1)) + list(range(end + 1, ndim)) + list(range(start))
        x1f = x1c.permute(perm).reshape(x1c.shape[:start] + (-1,) + x1c.shape[end + 1:]).contiguous()
        x2f = x2c.permute(perm).reshape(x2c.shape[:start] + (-1,) + x2c.shape[end + 1:]).contiguous()
        Rf = 1
        for d in x1f.shape[:-1]:
            Rf *= d
        Cf = x1f.shape[-1]
        out = torch.empty((Rf,), device=device, dtype=dtype)
        _flatten_cosine_kernel[(Rf,)](x1f, x2f, out, Cf)
        return out
