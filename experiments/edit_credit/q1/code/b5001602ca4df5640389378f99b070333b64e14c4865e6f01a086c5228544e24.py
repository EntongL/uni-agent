import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cumsum_leakyrelu_kernel(x_ptr, out_ptr, slope, C, HW, total_outer, BLOCK_C: tl.constexpr):
    # x shape: (B, C, H, W), cumsum along dim=1 (C), then LeakyReLU
    # x[b, c, h, w] is at flat index: b*C*HW + c*HW + h*W + w
    # outer = b*HW + h*W + w, range [0, B*HW)
    # Use fixed grid of 256 programs, loop with tl.num_programs(0)
    num_progs = tl.num_programs(0)
    pid = tl.program_id(0)
    for outer in range(pid, total_outer, num_progs):
        b = outer // HW
        hw = outer % HW
        base = b * C * HW + hw
        c_offsets = tl.arange(0, BLOCK_C)
        mask = c_offsets < C
        vals = tl.load(x_ptr + base + c_offsets * HW, mask=mask, other=0.0)
        result = tl.cumsum(vals, axis=0)
        result = tl.where(result > 0, result, slope * result)
        tl.store(out_ptr + base + c_offsets * HW, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_channels, leaky_relu_slope):
        super().__init__()
        self.leaky_relu_slope = leaky_relu_slope

    def forward(self, x):
        out = torch.empty_like(x)
        B, C, H, W = x.shape
        HW = H * W
        total_outer = B * HW
        BLOCK_C = 16  # power of 2 >= C
        grid = (256,)
        _cumsum_leakyrelu_kernel[grid](
            x, out, self.leaky_relu_slope, C, HW, total_outer,
            BLOCK_C=BLOCK_C,
        )
        return out
