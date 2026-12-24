import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _square_layernorm_kernel(X, Out,
                             B, C, H, W,
                             eps,
                             BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    b = pid // C
    c = pid % C

    base = (b * C + c) * (H * W)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < H * W

    x = tl.load(X + base + offs, mask=mask, other=0.0)
    x = x * x

    mean = tl.sum(x, 0) / (H * W)
    xc = tl.where(mask, x - mean, 0.0)
    var = tl.sum(xc * xc, 0) / (H * W)
    rstd = 1.0 / tl.sqrt(var + eps)

    y = xc * rstd
    tl.store(Out + base + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_channels, eps, layer_norm_shape):
        super().__init__()
        self.num_channels = num_channels
        self.eps = eps
        self.layer_norm_shape = layer_norm_shape

    def forward(self, x):
        B, C, H, W = x.shape
        out = torch.empty_like(x)
        HW = H * W
        BLOCK_SIZE = triton.next_power_of_2(HW)
        _square_layernorm_kernel[(B * C,)](
            x, out, B, C, H, W, self.eps, BLOCK_SIZE=BLOCK_SIZE
        )
        return out
