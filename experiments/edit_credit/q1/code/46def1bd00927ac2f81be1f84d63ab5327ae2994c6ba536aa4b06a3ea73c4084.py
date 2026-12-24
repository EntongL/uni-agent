import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cumsum_leakyrelu_kernel(x_ptr, out_ptr, N, C, H, W, slope,
                             BLOCK_C: tl.constexpr, BLOCK_HW: tl.constexpr):
    hw_total = H * W
    total = N * hw_total
    num_progs = tl.num_programs(0)
    pid0 = tl.program_id(0)
    for start in range(pid0, total, num_progs):
        n = start // hw_total
        hw = start % hw_total
        c = tl.arange(0, BLOCK_C)
        mask_c = c < C
        base = n * C * H * W + hw
        vals = tl.load(x_ptr + base + c * H * W, mask=mask_c, other=0.0)
        cum = tl.cumsum(vals, axis=0)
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
        grid = (256,)
        BLOCK_C = triton.next_power_of_2(C)
        _cumsum_leakyrelu_kernel[grid](
            x, out, N, C, H, W, self.leaky_relu_slope,
            BLOCK_C=BLOCK_C, BLOCK_HW=1,
            num_warps=4,
        )
        return out
