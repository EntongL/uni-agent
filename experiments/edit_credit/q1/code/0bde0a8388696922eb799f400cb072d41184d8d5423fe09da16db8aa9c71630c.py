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
    LRELU_SLOPE,
    BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(0)
    b = pid // (C * Hout * Wout)
    rem = pid % (C * Hout * Wout)
    c = rem // (Hout * Wout)
    oh = rem % Hout
    Wout_off = tl.arange(0, BLOCK_N)
    ow = Wout_off

    base = tl.full((BLOCK_N,), float('-inf'), tl.float32)
    for kh in tl.static_range(KH):
        for kw in tl.static_range(KW):
            ptr = x_ptr + (b * C + c) * H * W + (oh + kh) * W + (ow + kw)
            base = tl.maximum(base, tl.load(ptr))

    lrelu = tl.where(base > 0.0, base, base * LRELU_SLOPE)
    elu = tl.where(lrelu > 0.0, lrelu, tl.exp(lrelu) - 1.0)

    optr = out_ptr + (b * C + c) * Hout * Wout + oh * Wout + Wout_off
    tl.store(optr, elu)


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

        BLOCK_N = triton.next_power_of_2(Wout)
        grid = (B * C * Hout,)
        _maxpool_leakyrelu_elu_kernel[grid](
            x, out,
            C, H, W,
            self.kh, self.kw,
            Hout, Wout,
            self.lrelu_slope,
            BLOCK_N=BLOCK_N,
        )
        return out.flatten()
