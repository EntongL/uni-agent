import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_tril_bias_kernel(X, W, BIAS, OUT,
                            B, C, H, Wd,
                            BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    # Each program handles a (batch, channel) pair and tiles the H x W plane.
    # Reference semantics per (b, c, i, j):
    #   prelu = max(x,0) + w_c * min(x,0)
    #   out   = (prelu if i >= j else 0) + bias_c
    pid_b = tl.program_id(0)
    pid_c = tl.program_id(1)

    base = X + pid_b * (C * H * Wd) + pid_c * (H * Wd)
    out_base = OUT + pid_b * (C * H * Wd) + pid_c * (H * Wd)

    w = tl.load(W + pid_c)
    b = tl.load(BIAS + pid_c)

    for h0 in range(0, H, BLOCK_M):
        for w0 in range(0, Wd, BLOCK_N):
            rows = h0 + tl.arange(0, BLOCK_M)
            cols = w0 + tl.arange(0, BLOCK_N)
            mask_2d = (rows[:, None] < H) & (cols[None, :] < Wd)
            valid = mask_2d & (rows[:, None] >= cols[None, :])

            x = tl.load(base + rows[:, None] * Wd + cols[None, :],
                        mask=mask_2d, other=0.0)
            prelu = tl.maximum(x, 0.0) + w * tl.minimum(x, 0.0)
            y = tl.where(valid, prelu, 0.0) + b
            tl.store(out_base + rows[:, None] * Wd + cols[None, :], y, mask=mask_2d)


class ModelNew(nn.Module):
    def __init__(self, num_parameters, in_channels, bias_shape):
        super().__init__()
        self.num_parameters = num_parameters
        self.in_channels = in_channels
        self.bias_shape = bias_shape
        self.prelu = nn.PReLU(num_parameters)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        B, C, H, Wd = x.shape
        out = torch.empty_like(x)
        BLOCK_M = 32
        BLOCK_N = 32
        grid = (B, C)
        _prelu_tril_bias_kernel[grid](x, self.prelu.weight, self.bias.reshape(-1), out,
                                      B, C, H, Wd,
                                      BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out
