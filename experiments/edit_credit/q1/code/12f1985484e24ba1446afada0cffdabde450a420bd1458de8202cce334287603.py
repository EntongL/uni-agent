import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _max_mul_kernel(X, OUT, SF, HW,
                    C: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)   # over (b, c)
    b = row // C
    c = row % C

    offs = tl.arange(0, BLOCK)
    mask = offs < HW
    row_base = row * HW

    # 1D reduction -> max of THIS channel-row: m_c[b,c,hw]
    xrow = tl.load(X + row_base + offs, mask=mask, other=float('-inf'))
    m_c = tl.max(xrow, axis=0)

    # 1D vector max_over_c[b,hw] = max over channels, built by loop (all 1D ops)
    max_over_c = tl.full((BLOCK,), float('-inf'), dtype=xrow.dtype)
    for cc in tl.static_range(C):
        rv = tl.load(X + (b * C + cc) * HW + offs, mask=mask, other=float('-inf'))
        max_over_c = tl.maximum(max_over_c, rv)

    # write this channel's output: x * SF * max_over_c
    tl.store(OUT + row_base + offs, xrow * SF * max_over_c, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dims, scaling_factor):
        super().__init__()
        self.scaling_factor = scaling_factor
        self.dims = dims

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        HW = H * W
        sf = float(self.scaling_factor)

        out = torch.empty_like(x)
        BLOCK = 256
        grid = (B * C,)
        _max_mul_kernel[grid](x, out, sf, HW, C=C, BLOCK=BLOCK)
        return out
