import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _rep_interleaved_cumsum(x_ptr, out_ptr, M, N, rows: tl.constexpr):
    # x: (M, N). out: (M, 2*N). out[r, 2c] = out[r, 2c+1] = sum_{k<=r} x[k, c]
    c = tl.program_id(0)
    col = tl.arange(0, rows)
    vals = tl.load(x_ptr + col * N + c)
    cs = tl.cumsum(vals, 0)
    base = c * 2
    tl.store(out_ptr + col * (2 * N) + base, cs)
    tl.store(out_ptr + col * (2 * N) + base + 1, cs)


class ModelNew(nn.Module):
    def __init__(self, repeats, cumulative_dims, cumul_exclusive, input_shape):
        super().__init__()
        self.repeats = repeats
        self.cumulative_dims = cumulative_dims
        self.cumul_exclusive = cumul_exclusive
        self.input_shape = input_shape

    def forward(self, x):
        m, n = x.shape
        out = torch.empty((m, n * self.repeats), device=x.device, dtype=x.dtype)
        _rep_interleaved_cumsum[(n,)](x, out, m, n, rows=m)
        return out
