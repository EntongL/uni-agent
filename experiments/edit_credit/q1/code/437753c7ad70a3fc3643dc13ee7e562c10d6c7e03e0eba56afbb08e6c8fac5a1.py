import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _meshgrid_stack_tanh_kernel(
    x_ptr,
    out_ptr,
    in_features,
    total,
    BLOCK: tl.constexpr,
):
    # Reference:
    #   grid = torch.meshgrid(x, x)              # default indexing='xy'
    #     grid[0][i, j] = x[j]
    #     grid[1][i, j] = x[i]
    #   flat = torch.stack(grid, dim=2).reshape(-1, in_features)
    #     flat[0] = x[0], flat[1] = x[1], ..., flat[n-1] = x[n-1]   (inner j)
    #     flat[n] = x[0], ...
    #     flat[i * n + j] = x[j]
    #   out = tanh(flat)   # 1-D of length n*n
    base = tl.program_id(0) * BLOCK
    nprog = tl.num_programs(0)
    step = nprog * BLOCK
    n = in_features
    for start in range(base, total, step):
        m = start + tl.arange(0, BLOCK)
        mask = m < total
        j = m % n
        x_j = tl.load(x_ptr + j, mask=mask, other=0.0)
        # tanh(z) = 1 - 2 / (exp(2z) + 1)
        tanh_j = 1.0 - 2.0 / (tl.exp(2.0 * x_j) + 1.0)
        tl.store(out_ptr + m, tanh_j, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super(ModelNew, self).__init__()
        self.in_features = in_features

    def forward(self, x):
        n = self.in_features
        out = torch.empty((n * n,), dtype=x.dtype, device=x.device)
        total = n * n
        BLOCK = 256
        grid = (256,)
        _meshgrid_stack_tanh_kernel[grid](x, out, n, total, BLOCK=BLOCK)
        return out
