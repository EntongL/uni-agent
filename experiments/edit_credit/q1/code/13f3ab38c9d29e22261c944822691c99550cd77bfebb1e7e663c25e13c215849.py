import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flatten_mean_kernel(x_ptr, mean_ptr, out_ptr,
                         N, D, mean_dim, BLOCK: tl.constexpr):
    n = tl.program_id(0)
    base = x_ptr + n * D

    if mean_dim == 1:
        acc = tl.zeros((BLOCK,), dtype=x_ptr.dtype.element_ty)
        for off in range(0, D, BLOCK):
            cols = off + tl.arange(0, BLOCK)
            mask = cols < D
            acc += tl.load(base + cols, mask=mask, other=0.0)
        result = tl.sum(acc) / D
    else:
        # mean_dim == 0 : mean over the leading (batch) axis
        acc = tl.zeros((BLOCK,), dtype=x_ptr.dtype.element_ty)
        for off in range(0, D, BLOCK):
            cols = off + tl.arange(0, BLOCK)
            mask = cols < D
            vals = tl.zeros((BLOCK,), dtype=x_ptr.dtype.element_ty)
            for k in range(0, N):
                vals += tl.load(x_ptr + (k * D + cols), mask=mask, other=0.0)
            acc += vals
        result = acc / N

    m = tl.load(mean_ptr)
    if mean_dim == 1:
        tl.store(out_ptr + n, result + m)
    else:
        cols = tl.arange(0, BLOCK)
        mask = cols < D
        tl.store(out_ptr + cols, result + m, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, mean_dim):
        super().__init__()
        self.mean = nn.Parameter(torch.tensor(0.0))
        self.mean_dim = mean_dim

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        N = shape[0]
        D = 1
        for d in shape[1:]:
            D *= d
        if self.mean_dim == 0:
            out = torch.empty(D, dtype=x.dtype, device=x.device)
            grid = (triton.cdiv(D, 1024),)
            _flatten_mean_kernel[grid](x, self.mean, out, N, D, 0, BLOCK=1024)
        else:
            out = torch.empty(N, dtype=x.dtype, device=x.device)
            grid = (N,)
            _flatten_mean_kernel[grid](x, self.mean, out, N, D, 1, BLOCK=1024)
        return out
