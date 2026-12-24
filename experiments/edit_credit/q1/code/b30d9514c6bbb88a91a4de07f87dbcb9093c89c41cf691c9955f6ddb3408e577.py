import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _meshgrid_stack_tanh_kernel(x_ptr, out_ptr, m, in_features, BLOCK: tl.constexpr):
    # Reproduce reference:
    #   grid = meshgrid(x, x)          # two [m, m] tensors
    #   stacked = stack(grid, dim=2)   # [m, m, 2]
    #   flat = stacked.reshape(-1, in_features)
    #   out = tanh(flat)
    # The elementwise tanh is applied over flat's full numel = m*m*2,
    # so the kernel writes flat's numel elements (row-major) with tanh applied.
    total = m * m * 2
    off = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = off < total
    # flat element index -> (i, j, c): c fastest (size 2), then j (size m), then i
    c = off % 2
    ij = off // 2
    j = ij % m
    i = ij // m
    # stacked[i, j, c] = x[j] if c == 0 else x[i]
    val = tl.where(c == 0, tl.load(x_ptr + j, mask=mask, other=0.0),
                   tl.load(x_ptr + i, mask=mask, other=0.0))
    tl.store(out_ptr + off, tl.math.tanh(val), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        x = x.reshape(-1)
        m = x.numel()
        numel = m * m * 2
        out = torch.empty((numel,), device=x.device, dtype=x.dtype)
        BLOCK = 128
        grid = ((numel + BLOCK - 1) // BLOCK,)
        _meshgrid_stack_tanh_kernel[grid](x, out, m, self.in_features, BLOCK=BLOCK)
        return out.reshape(-1, self.in_features)
