import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_triu_bias_kernel(X, Bias, Out,
                            H, W,
                            BLOCK_W: tl.constexpr):
    b = tl.program_id(0)
    r = tl.program_id(1)
    cols = tl.arange(0, BLOCK_W)
    col_valid = cols < W

    x_ptrs = X + (b * H + r) * W + cols
    xv = tl.load(x_ptrs, mask=col_valid, other=0.0)
    xv = tl.minimum(tl.maximum(xv, 0.0), 1.0)

    # triu on the last two dims: keep element (r, c) iff r <= c, else 0
    triu_mask = (r <= cols) & col_valid
    xv = tl.where(triu_mask, xv, 0.0)

    bias_ptrs = Bias + r * W + cols
    bv = tl.load(bias_ptrs, mask=col_valid, other=0.0)

    out = xv + bv
    out_ptrs = Out + (b * H + r) * W + cols
    tl.store(out_ptrs, out, mask=col_valid)


class ModelNew(nn.Module):
    def __init__(self, bias_shape):
        super().__init__()
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        B, H, W = x.shape
        out = torch.empty_like(x)
        BLOCK_W = triton.next_power_of_2(W)
        _clamp_triu_bias_kernel[(B, H)](x, self.bias, out, H, W, BLOCK_W=BLOCK_W)
        return out
