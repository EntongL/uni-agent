import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isin_gelu_kernel(x_ptr, values_ptr, out_ptr, n_elements, n_values,
                      BLOCK_X: tl.constexpr):
    offs = tl.arange(0, BLOCK_X)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    match = tl.zeros([BLOCK_X], dtype=tl.int32)
    for v in range(0, n_values):
        val = tl.load(values_ptr + v)
        match += tl.where(x == val, 1, 0)
    keep = (match > 0) & mask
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
        buf = torch.empty(n, dtype=x.dtype, device=x.device)
        BLOCK_X = triton.next_power_of_2(n)
        _isin_gelu_kernel[(1,)](x, self.values, buf, n, n_values,
                                BLOCK_X=BLOCK_X)
        count = torch.isin(x, self.values).sum()
        return buf[:count]
