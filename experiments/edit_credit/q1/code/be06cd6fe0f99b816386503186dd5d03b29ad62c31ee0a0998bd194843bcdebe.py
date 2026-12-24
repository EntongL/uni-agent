import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cosine_row_kernel(
    X1, X2, D,
    C,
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
        sum1 += tl.sum(a * a, 0) * 1.0
        sum2 += tl.sum(b * b, 0) * 1.0
        dot += tl.sum(a * b, 0) * 1.0
    denom = tl.sqrt(sum1) * tl.sqrt(sum2)
    denom = tl.where(denom > 0.0, denom, 1.0)
    tl.store(D + r, dot / denom)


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

        leading = 1
        for i in range(start):
            leading *= orig_shape[i]
        trailing = 1
        for i in range(end + 1, ndim):
            trailing *= orig_shape[i]
        C = leading * trailing

        x1 = x1.contiguous()
        x2 = x2.contiguous()

        sim = torch.empty((leading,), device=x1.device, dtype=x1.dtype)
        _cosine_row_kernel[(leading,)](x1, x2, sim, C, BLOCK_SIZE=1024)

        out4d = sim.unsqueeze(-1).expand((leading,) + (1,) * (ndim - 1)).contiguous()
        return out4d.float()
