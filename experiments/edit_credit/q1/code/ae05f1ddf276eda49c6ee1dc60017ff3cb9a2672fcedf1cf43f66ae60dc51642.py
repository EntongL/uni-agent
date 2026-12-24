import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _meshgrid_stack_tanh_kernel(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
    # Output layout: [i][j] = tanh(stack(x[j], x[i]))
    # element at row r, col c where r = i*n + j
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    nmask = row < n * n
    i = row // n
    j = row % n
    xj = tl.load(x_ptr + j, mask=nmask, other=0.0)
    xi = tl.load(x_ptr + i, mask=nmask, other=0.0)
    # stack along last dim: [xj, xi]
    c = tl.arange(0, 2)
    # gather: for channel 0 -> xj, channel 1 -> xi
    vals = tl.where(c[None, :] == 0, xj[:, None], xi[:, None])
    out = tl.math.tanh(vals)
    # write to out_ptr with shape [n*n, 2]
    out_off = row[:, None] * 2 + c[None, :]
    tl.store(out_ptr + out_off, out, mask=nmask[:, None])


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        x = x.reshape(-1)
        n = x.numel()
        out = torch.empty((n * n, self.in_features), device=x.device, dtype=x.dtype)
        BLOCK = 128
        grid = ((n * n + BLOCK - 1) // BLOCK,)
        _meshgrid_stack_tanh_kernel[grid](x, out, n, BLOCK=BLOCK)
        return out
