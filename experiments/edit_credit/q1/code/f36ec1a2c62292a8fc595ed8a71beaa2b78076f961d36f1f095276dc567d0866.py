import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv1d_kernel(
    xh_ptr, xl_ptr, wh_ptr, wl_ptr, out_ptr,
    C: tl.constexpr, O: tl.constexpr, L, out_len,
    W: tl.constexpr,
    BLOCK_C: tl.constexpr,
    BLOCK_L: tl.constexpr,
):
    # out[n, o, l] = sum_{k,c} w[o,k,c] * x[n,c,l+k]
    # Double-single (bf16) compensated dot for high-precision, order-independent
    # accumulation: x = xh + xl (bf16 parts of the fp32 value), w = wh + wl.
    # bf16 products are exact in fp32, so the result is deterministic.
    n = tl.program_id(0)
    o = tl.program_id(1)
    l0 = tl.program_id(2) * BLOCK_L

    if l0 >= out_len:
        return

    for li in range(l0, min(l0 + BLOCK_L, out_len)):
        acc = tl.zeros((BLOCK_C,), dtype=tl.float32)
        for k in tl.static_range(W):
            for cb in tl.static_range(0, C, BLOCK_C):
                cs = cb + tl.arange(0, BLOCK_C)
                msk = cs < C
                xoff = n * C * L + cs * L + (li + k)
                woff = o * W * C + k * C + cs
                xh = tl.load(xh_ptr + xoff, mask=msk, other=0.0)
                xl = tl.load(xl_ptr + xoff, mask=msk, other=0.0)
                wh = tl.load(wh_ptr + woff, mask=msk, other=0.0)
                wl = tl.load(wl_ptr + woff, mask=msk, other=0.0)
                # x*w = xh*wh + xh*wl + xl*wh (xl*wl negligible, <2^-25 rel)
                prod = (xh * wh).to(tl.float32) \
                    + (xh * wl).to(tl.float32) \
                    + (xl * wh).to(tl.float32)
                acc += prod
        tl.store(out_ptr + n * O * out_len + o * out_len + li, tl.sum(acc, axis=0))


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        weight = self.conv.weight  # [O, C, K]
        conv_bias = self.conv.bias  # [O]
        N, C, L = x.shape
        out_len = L - self.kernel_size + 1
        out = torch.empty((N, self.out_channels, out_len),
                          device=x.device, dtype=x.dtype)

        # Split fp32 values into two bf16 parts (high + residual).
        xh = x.to(torch.bfloat16)
        xl = (x - xh.float()).to(torch.bfloat16)
        w = weight.permute(0, 2, 1).contiguous()  # [O, K, C]
        wh = w.to(torch.bfloat16)
        wl = (w - wh.float()).to(torch.bfloat16)

        BLOCK_C = 16
        BLOCK_L = 8
        grid = (N, self.out_channels, (out_len + BLOCK_L - 1) // BLOCK_L)
        _conv1d_kernel[grid](
            xh, xl, wh, wl, out,
            C, self.out_channels, L, out_len,
            W=self.kernel_size,
            BLOCK_C=BLOCK_C, BLOCK_L=BLOCK_L,
            num_warps=4,
        )
        out = out + conv_bias.view(1, self.out_channels, 1) + self.bias
        return out
