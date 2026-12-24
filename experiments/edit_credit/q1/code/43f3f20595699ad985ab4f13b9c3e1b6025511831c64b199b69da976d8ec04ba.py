import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flatten_mean_kernel(x_ptr, mean_ptr, out_ptr, D, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < D
    vals = tl.load(x_ptr + pid * D + cols, mask=mask, other=0.0)
    m = tl.load(mean_ptr)
    res = tl.sum(vals) / D + m
    tl.store(out_ptr + pid, res)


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
            _flatten_mean_kernel[(N,)](x, self.mean, out, D, BLOCK=4096)
        else:
            out = torch.empty(D, dtype=x.dtype, device=x.device)
            _flatten_mean_kernel[(D,)](x.t().contiguous(), self.mean, out, N, BLOCK=4096)
        return out
