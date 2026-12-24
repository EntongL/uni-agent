import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cos_bias_kernel(X, B, Out, N, HW, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    x_mask = offs < N
    # bias element for out[offs] is bias[offs mod HW]; for C=1 this is the
    # per-spatial-channel value. Use the same pointer-add codepath as X so the
    # element mapping is identical to the (known-correct) X load.
    b_idx = offs % HW
    b_mask = offs < HW
    x = tl.load(X + offs, mask=x_mask)
    b = tl.load(B + b_idx, mask=b_mask)
    out = tl.cos(x) + b
    tl.store(Out + offs, out, mask=x_mask)


class ModelNew(nn.Module):
    def __init__(self, bias_shape):
        super().__init__()
        self.bias = nn.ParameterList([nn.Parameter(torch.randn(bias_shape))])

    def forward(self, x):
        B, C, H, W = x.shape
        N = B * C * H * W
        HW = H * W
        out = torch.empty_like(x)
        BLOCK_SIZE = 128
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _cos_bias_kernel[grid](x, self.bias[0], out, N, HW, BLOCK_SIZE=BLOCK_SIZE)
        return out
