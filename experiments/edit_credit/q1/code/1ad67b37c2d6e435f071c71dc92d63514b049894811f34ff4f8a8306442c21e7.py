import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _maxpool_leakyrelu_elu_kernel(
    x_ptr, out_ptr,
    B, C, H, W, H_out, W_out,
    KH, KW,
    neg_slope,
    BLOCK_SIZE: tl.constexpr,
):
    # grid = (C * H_out * W_out); loop over batch inside
    p = tl.program_id(0)
    c = p // (H_out * W_out)
    rem = p % (H_out * W_out)
    oh = rem // W_out
    ow = rem % W_out

    ih0 = oh * KH
    iw0 = ow * KW

    offs_c = tl.arange(0, BLOCK_SIZE)
    mask_c = offs_c < C

    for b in range(B):
        in_c = b * C + c
        out_c = b * C + c

        m = tl.full((BLOCK_SIZE,), float("-inf"), dtype=x_ptr.dtype.element_ty)
        for k in range(KH * KW):
            kh = k // KW
            kw = k % KW
            ih = ih0 + kh
            iw = iw0 + kw
            in_base = x_ptr + ((in_c) * H + ih) * W + iw
            xval = tl.load(in_base + offs_c, mask=mask_c, other=float("-inf"))
            m = tl.maximum(m, xval)

        # LeakyReLU
        m = tl.where(m > 0.0, m, m * neg_slope)

        # ELU
        pos = m > 0.0
        expm = tl.exp(m)
        val = tl.where(pos, m, expm - 1.0)

        out_base = out_ptr + ((out_c) * H_out + oh) * W_out + ow
        tl.store(out_base + offs_c, val, mask=mask_c)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        if isinstance(kernel_size, (tuple, list)):
            self.kh = int(kernel_size[0])
            self.kw = int(kernel_size[1])
        else:
            self.kh = int(kernel_size)
            self.kw = int(kernel_size)
        self.neg_slope = 0.01

    def forward(self, x):
        B, C, H, W = x.shape
        kh, kw = self.kh, self.kw
        H_out = (H - kh) // kh + 1
        W_out = (W - kw) // kw + 1
        out = torch.empty((B, C, H_out, W_out), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = triton.next_power_of_2(max(1, C))
        grid = (C * H_out * W_out,)
        _maxpool_leakyrelu_elu_kernel[grid](
            x, out, B, C, H, W, H_out, W_out, kh, kw,
            self.neg_slope,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
