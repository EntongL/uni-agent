import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _abs_isin_kernel(X, ISIN, OUT, x_numel, ISIN_M: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < x_numel
    x = tl.load(X + offs, mask=mask, other=0.0)
    ax = tl.abs(x)
    # For each x element, check if it equals any element in ISIN.
    # ISIN_M is small (<= 256). Load the full isin vector and compare.
    isin_offs = tl.arange(0, ISIN_M)
    isin_vals = tl.load(ISIN + isin_offs)
    # shape: [BLOCK_SIZE, ISIN_M]
    cmp = (ax[:, None] == isin_vals[None, :])
    found = tl.max(cmp.to(tl.int32), axis=1)
    out = found.to(tl.int8)
    tl.store(OUT + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, bias_shape):
        super().__init__()
        self.isin_input = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        x_numel = x.numel()
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        ISIN_M = self.isin_input.numel()
        # Round up ISIN_M to a power of two for the vector load.
        isin_pow2 = triton.next_power_of_2(ISIN_M)
        BLOCK_SIZE = 256
        grid = (triton.cdiv(x_numel, BLOCK_SIZE),)
        _abs_isin_kernel[grid](x, self.isin_input, out, x_numel, isin_pow2, BLOCK_SIZE)
        return out
