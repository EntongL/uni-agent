import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_expm1_bias_kernel(
    x_ptr, bias_ptr, out_ptr,
    in_h, in_w,
    out_h, out_w,
    BLOCK: tl.constexpr,
):
    # grid: (out_h, out_w / BLOCK, in_channels)
    oh = tl.program_id(0)
    ow_block = tl.program_id(1)
    ch = tl.program_id(2)

    ow0 = ow_block * BLOCK
    ow = ow0 + tl.arange(0, BLOCK)

    # input coords: output is padded by 1 on each side
    ih = oh - 1
    iw = ow - 1

    in_h_valid = (ih >= 0) & (ih < in_h)
    in_w_valid = (iw >= 0) & (iw < in_w)
    valid = in_h_valid & in_w_valid

    # input layout: (batch, in_channels, in_h, in_w)
    # output layout: (batch, in_channels, out_h, out_w)
    # We process all batches in a loop.
    batch_size = out_ptr.shape[0]
    for b in range(0, batch_size):
        in_off = ((b * in_h + ih) * in_w) + iw
        x = tl.load(x_ptr + (b * in_h + ih) * in_w + iw,
                    mask=valid, other=0.0)
        val = tl.exp(x) - 1.0
        bias = tl.load(bias_ptr + ch)
        result = val + bias
        out_off = ((b * out_h + oh) * out_w) + ow
        tl.store(out_ptr + out_off, result, mask=(ow < out_w))


class ModelNew(nn.Module):
    def __init__(self, padding_size, bias_shape):
        super().__init__()
        self.padding_size = padding_size
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        batch, in_channels, in_h, in_w = x.shape
        pad_l, pad_r, pad_t, pad_b = self.padding_size
        out_h = in_h + pad_t + pad_b
        out_w = in_w + pad_l + pad_r
        out = torch.empty((batch, in_channels, out_h, out_w),
                          device=x.device, dtype=x.dtype)

        BLOCK = 128
        grid = (out_h, (out_w + BLOCK - 1) // BLOCK, in_channels)
        _pad_expm1_bias_kernel[grid](
            x, self.bias, out,
            in_h, in_w, out_h, out_w,
            BLOCK=BLOCK,
        )
        return out
