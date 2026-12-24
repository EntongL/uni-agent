import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flatten_mean_kernel(x_ptr, mean_ptr, out_ptr, total, N,
                         BLOCK: tl.constexpr):
    n = tl.program_id(0)
    base = n * total
    acc = 0.0
    for off in range(0, total, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < total
        vals = tl.load(x_ptr + base + idx, mask=mask, other=0.0)
        acc += tl.sum(vals, axis=0)
    result = acc / total
    m = tl.load(mean_ptr)
    tl.store(out_ptr + n, result + m)


class ModelNew(nn.Module):
    def __init__(self, mean_dim):
        super().__init__()
        self.mean = nn.Parameter(torch.tensor(0.0))
        self.mean_dim = mean_dim

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        N = shape[0]
        total = x.numel() // N
        out = torch.empty((N,), dtype=x.dtype, device=x.device)
        grid = (N,)
        _flatten_mean_kernel[grid](x, self.mean, out, total, N, BLOCK=4096)
        return out
