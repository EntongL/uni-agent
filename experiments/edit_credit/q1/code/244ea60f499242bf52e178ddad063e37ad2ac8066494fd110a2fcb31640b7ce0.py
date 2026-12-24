import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cumsum_leakyrelu_kernel(x_ptr, out_ptr, N, C, H, W, slope,
                             BLOCK_C: tl.constexpr, BLOCK_HW: tl.constexpr):
    pid = tl.program_id(0)
    # Each program handles one (n, hw) position across all channels.
    # Layout: [N, C, H, W]; dim=1 is C.
    # Total hw = H*W. pid encodes (n, hw).
    hw_total = H * W
    n = pid // hw_total
    hw = pid % hw_total

    # Load the row of C values for this (n, hw)
    c = tl.arange(0, BLOCK_C)
    mask_c = c < C
    # x is [N, C, H, W]; index = n*C*H*W + c*H*W + hw
    base = n * C * H * W + hw
    vals = tl.load(x_ptr + base + c * H * W, mask=mask_c, other=0.0)
    # Inclusive cumsum along C
    cum = tl.cumsum(vals, axis=0)
    # LeakyReLU
    res = tl.where(cum > 0, cum, cum * slope)
    tl.store(out_ptr + base + c * H * W, res, mask=mask_c)


class ModelNew(nn.Module):
    def __init__(self, input_channels, leaky_relu_slope):
        super().__init__()
        self.leaky_relu_slope = leaky_relu_slope

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        N, C, H, W = x.shape
        hw_total = H * W
        grid = (N * hw_total,)
        BLOCK_C = triton.next_power_of_2(C)
        _cumsum_leakyrelu_kernel[grid](
            x, out, N, C, H, W, self.leaky_relu_slope,
            BLOCK_C=BLOCK_C, BLOCK_HW=1,
            num_warps=4,
        )
        return out
