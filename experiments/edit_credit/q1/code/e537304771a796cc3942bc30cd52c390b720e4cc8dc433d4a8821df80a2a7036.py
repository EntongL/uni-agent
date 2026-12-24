import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log1p_glu_kernel(X, Out,
                      B, C, H, W,
                      BLOCK_SIZE: tl.constexpr):
    # One program per contiguous row of W elements.  Every load and store is a
    # single contiguous run of W floats, so there are no strided or
    # cross-batch accesses (which corrupt scattered elements on the NPU).
    row = tl.program_id(0)

    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < W

    # a = log1p(x[batch, c, hw, :])
    a_base = X + (row * 2 + 0) * W
    a = tl.load(a_base + offs, mask=mask, other=0.0)

    # b = log1p(x[batch, C + c, hw, :])
    b_base = X + (row * 2 + 1) * W
    b = tl.load(b_base + offs, mask=mask, other=0.0)

    a = tl.log(a + 1.0)
    b = tl.log(b + 1.0)
    out = a * tl.sigmoid(b)

    obase = Out + row * W
    tl.store(obase + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.in_channels = in_channels

    def forward(self, x):
        B, C2, H, W = x.shape
        C = C2 // 2
        out = torch.empty((B, C, H, W), device=x.device, dtype=x.dtype)
        grid = (B * C * H * W,)
        _log1p_glu_kernel[grid](x, out, B, C, H, W, BLOCK_SIZE=triton.next_power_of_2(W))
        return out
