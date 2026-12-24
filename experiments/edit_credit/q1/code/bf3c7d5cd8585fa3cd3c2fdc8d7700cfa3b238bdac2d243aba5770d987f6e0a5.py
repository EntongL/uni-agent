import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flatten_mean_row_kernel(x_ptr, mean_ptr, out_ptr,
                             D, BLOCK: tl.constexpr):
    n = tl.program_id(0)
    base = x_ptr + n * D
    acc = tl.zeros((BLOCK,), dtype=x_ptr.dtype.element_ty)
    for off in range(0, D, BLOCK):
        cols = off + tl.arange(0, BLOCK)
        mask = cols < D
        acc += tl.load(base + cols, mask=mask, other=0.0)
    result = tl.sum(acc) / D
    m = tl.load(mean_ptr)
    cols = tl.arange(0, BLOCK)
    tl.store(out_ptr + n + cols, result + m, mask=(cols == 0))


@triton.jit
def _flatten_mean_batch_kernel(x_ptr, mean_ptr, out_ptr,
                               N, D, BLOCK: tl.constexpr):
    c = tl.program_id(0)
    acc = tl.zeros((BLOCK,), dtype=x_ptr.dtype.element_ty)
    for k in range(0, N):
        cols = c * BLOCK + tl.arange(0, BLOCK)
        mask = cols < D
        acc += tl.load(x_ptr + k * D + cols, mask=mask, other=0.0)
    m = tl.load(mean_ptr)
    cols = c * BLOCK + tl.arange(0, BLOCK)
    mask = cols < D
    tl.store(out_ptr + cols, acc / N + m, mask=mask)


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
        if self.mean_dim == 1:
            out = torch.empty(N, dtype=x.dtype, device=x.device)
            _flatten_mean_row_kernel[(N,)](x, self.mean, out, D, BLOCK=1024)
        elif self.mean_dim == 0:
            out = torch.empty(D, dtype=x.dtype, device=x.device)
            _flatten_mean_batch_kernel[(triton.cdiv(D, 1024),)](
                x, self.mean, out, N, D, BLOCK=1024)
        else:
            xf = x.reshape(N, D)
            flat = torch.mean(xf, dim=0)
            out = flat + self.mean
        return out
