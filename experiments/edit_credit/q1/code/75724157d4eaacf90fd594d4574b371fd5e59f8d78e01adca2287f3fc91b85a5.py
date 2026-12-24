import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _maxpool_leakyrelu_elu_kernel(
    x_ptr, out_ptr,
    C, H, W,
    KH, KW,
    rows_per_c, total_elems,
    LRELU_SLOPE,
    BLOCK_W: tl.constexpr,
):
    pid = tl.program_id(0)
    stride = tl.num_programs(0)

    Hout = H - KH + 1
    Wout = W - KW + 1

    p = pid
    while p < total_elems:
        b = p // (C * rows_per_c)
        rem = p % (C * rows_per_c)
        c = rem // rows_per_c
        r = rem % rows_per_c
        oh = r // Wout
        ow = r % Wout

        x_base = x_ptr + b * C * H * W + c * H * W

        base = tl.full((BLOCK_W,), float('-inf'), tl.float32)
        for kh in tl.range(KH):
            for kw in tl.range(KW):
                row = x_base + (oh + kh) * W
                offs = ow + kw + tl.arange(0, BLOCK_W)
                vals = tl.load(row + offs)
                base = tl.maximum(base, vals)

        lrelu = tl.where(base > 0.0, base, base * LRELU_SLOPE)
        elu = tl.where(lrelu > 0.0, lrelu, tl.exp(lrelu) - 1.0)

        out_base = out_ptr + b * C * Hout * Wout + c * Hout * Wout + oh * Wout
        tl.store(out_base + ow + tl.arange(0, BLOCK_W), elu)

        p += stride


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kh = kernel_size[0]
        self.kw = kernel_size[1]
        self.lrelu_slope = 0.01  # nn.LeakyReLU default negative_slope

    def forward(self, x):
        B, C, H, W = x.shape
        Hout = H - self.kh + 1
        Wout = W - self.kw + 1
        out = torch.empty((B, C, Hout, Wout), dtype=x.dtype, device=x.device)

        rows_per_c = Hout * Wout
        total_elems = B * C * Hout * Wout

        BLOCK_W = triton.next_power_of_2(Wout)
        g = triton.next_power_of_2(total_elems)
        while g > 32768:
            g //= 2
        grid = (g,)
        _maxpool_leakyrelu_elu_kernel[grid](
            x, out,
            C, H, W,
            self.kh, self.kw,
            rows_per_c, total_elems,
            self.lrelu_slope,
            BLOCK_W=BLOCK_W,
        )
        return out
