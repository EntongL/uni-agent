import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flatten_cosine_kernel(
    X1, X2, Out,
    C, S,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    offs_c = tl.arange(0, BLOCK_SIZE)
    base1 = X1 + row * S
    base2 = X2 + row * S
    sum1 = tl.zeros((), dtype=X1.dtype.element_ty)
    sum2 = tl.zeros((), dtype=X1.dtype.element_ty)
    dot = tl.zeros((), dtype=X1.dtype.element_ty)
    for start in tl.range(0, C, BLOCK_SIZE):
        idx = start + offs_c
        mask = idx < C
        a = tl.load(base1 + idx, mask=mask, other=0.0)
        b = tl.load(base2 + idx, mask=mask, other=0.0)
        sum1 += tl.sum(a * a)
        sum2 += tl.sum(b * b)
        dot += tl.sum(a * b)
    denom = tl.sqrt(sum1) * tl.sqrt(sum2)
    denom = tl.where(denom > 0.0, denom, 1.0)
    out = dot / denom
    tl.store(Out + row, out)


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
        S = C  # contiguous flatten per row

        x1 = x1.contiguous()
        x2 = x2.contiguous()

        out = torch.empty((leading,), device=x1.device, dtype=x1.dtype)

        BLOCK_SIZE = 1024
        grid = (leading,)
        _flatten_cosine_kernel[grid](
            x1, x2, out,
            C, S,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
