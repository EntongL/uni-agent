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
    Hout, Wout,
    total_elems,
    LRELU_SLOPE,
):
    pid = tl.program_id(0)
    stride = tl.num_programs(0)

    p = pid
    while p < total_elems:
        b = p // (C * Hout * Wout)
        rem = p % (C * Hout * Wout)
        c = rem // (Hout * Wout)
        r = rem % (Hout * Wout)
        oh = r // Wout
        ow = r % Wout

        x_base = x_ptr + b * C * H * W + c * H * W

        # scalar reduction over the KH x KW window (one element per program)
        base = tl.full((), float('-inf'), tl.float32)
        for kh in tl.range(KH):
            for kw in tl.range(KW):
                idx = x_base + (oh + kh) * W + (ow + kw)
                base = tl.maximum(base, tl.load(idx))

        lrelu = tl.where(base > 0.0, base, base * LRELU_SLOPE)
        elu = tl.where(lrelu > 0.0, lrelu, tl.exp(lrelu) - 1.0)

        out_idx = out_ptr + b * C * Hout * Wout + c * Hout * Wout + oh * Wout + ow
        tl.store(out_idx, elu)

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

        total_elems = B * C * Hout * Wout

        g = triton.next_power_of_2(total_elems)
        while g > 32768:
            g //= 2
        grid = (g,)
        _maxpool_leakyrelu_elu_kernel[grid](
            x, out,
            C, H, W,
            self.kh, self.kw,
            Hout, Wout,
            total_elems,
            self.lrelu_slope,
        )
        return out
