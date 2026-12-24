import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isin_gelu_kernel(x_ptr, values_ptr, out_ptr, n_elements, n_values,
                      BLOCK_X: tl.constexpr, BLOCK_V: tl.constexpr):
    offs = tl.arange(0, BLOCK_X)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    voffs = tl.arange(0, BLOCK_V)
    vmask = voffs < n_values
    values = tl.load(values_ptr + voffs, mask=vmask, other=0.0)
    match = tl.max(tl.where(x[:, None] == values[None, :], 1, 0), axis=1)
    keep = (match == 1) & mask
    y = 0.5 * x * (1.0 + tl.math.erf(x * 0.7071067811865476))
    cum = tl.cumsum(keep.to(tl.int32), axis=0)
    out_offs = tl.where(keep, cum - 1, 0)
    tl.store(out_ptr + out_offs, y, mask=keep)


class ModelNew(nn.Module):
    def __init__(self, input_shape, values_shape):
        super().__init__()
        self.gelu = nn.GELU()
        self.values = nn.Parameter(torch.randn(values_shape))

    def forward(self, x):
        n = x.numel()
        n_values = self.values.numel()
        mask = torch.isin(x, self.values)
        count = int(mask.sum().item())
        out = torch.empty(count, dtype=x.dtype, device=x.device)
        if count > 0:
            BLOCK_X = triton.next_power_of_2(n)
            BLOCK_V = triton.next_power_of_2(n_values)
            _isin_gelu_kernel[(1,)](x, self.values, out, n, n_values,
                                    BLOCK_X=BLOCK_X, BLOCK_V=BLOCK_V)
        return out
