import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flatten_mean_kernel(x_ptr, mean_ptr, out_ptr,
                         N, D, mean_dim,
                         BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    base = x_ptr + pid * D
    acc = tl.zeros((BLOCK,), dtype=x_ptr.dtype.element_ty)
    for off in range(0, D, BLOCK):
        cols = off + tl.arange(0, BLOCK)
        mask = cols < D
        acc += tl.load(base + cols, mask=mask, other=0.0)
    if mean_dim == 1:
        result = tl.sum(acc) / D
        m = tl.load(mean_ptr)
        tl.store(out_ptr + pid, result + m)
    else:
        m = tl.load(mean_ptr)
        cols = tl.arange(0, BLOCK)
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
            _flatten_mean_kernel[(N,)](x, self.mean, out, N, D, 1, BLOCK=1024)
        else:
            out = torch.empty(D, dtype=x.dtype, device=x.device)
            _flatten_mean_kernel[(triton.cdiv(D, 1024),)](
                x, self.mean, out, N, D, 0, BLOCK=1024)
        return out
