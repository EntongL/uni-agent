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
    #   grid = torch.meshgrid(x, x)            # two (n, n) tensors
    #   flat = torch.stack(grid, dim=2).reshape(-1, n)
    #   out  = tanh(flat)
    # With default indexing='xy':
    #   grid[0][i, j] = x[j]
    #   grid[1][i, j] = x[i]
    # stacked[i, j] = [x[j], x[i]] -> flattened in row-major (i major, j minor).
    # Output row = i * n + j (0 <= row < n*n):
    #   col 0 = tanh(x[j]), col 1 = tanh(x[i])
    base = tl.program_id(0) * BLOCK
    nprog = tl.num_programs(0)
    step = nprog * BLOCK
    n = in_features
    for start in range(base, total, step):
        m = start + tl.arange(0, BLOCK)
        mask = m < total
        # m indexes flattened output row: row = i * n + j
        i = m // n
        j = m % n
        x_i = tl.load(x_ptr + i, mask=mask, other=0.0)
        x_j = tl.load(x_ptr + j, mask=mask, other=0.0)
        # tanh(z) = 1 - 2 / (exp(2z) + 1)
        tanh_j = 1.0 - 2.0 / (tl.exp(2.0 * x_j) + 1.0)
        tanh_i = 1.0 - 2.0 / (tl.exp(2.0 * x_i) + 1.0)
        # output has 2 columns: [x_j, x[i]]
        col0 = m * 2
        col1 = m * 2 + 1
        tl.store(out_ptr + col0, tanh_j, mask=mask)
        tl.store(out_ptr + col1, tanh_i, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super(ModelNew, self).__init__()
        self.in_features = in_features

    def forward(self, x):
        n = self.in_features
        out = torch.empty((n * n, 2), dtype=x.dtype, device=x.device)
        total = n * n
        BLOCK = 256
        grid = (256,)
        _meshgrid_stack_tanh_kernel[grid](x, out, n, total, BLOCK=BLOCK)
        return out
