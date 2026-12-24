import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_expm1_bias_kernel(
    x_ptr, bias_ptr, out_ptr,
    batch, in_h, in_w,
    out_h, out_w,
    pad_l, pad_r, pad_t, pad_b,
    BLOCK: tl.constexpr,
):
    # grid: (out_h, cdiv(out_w, BLOCK), in_channels)
    oh = tl.program_id(0)
    ow_block = tl.program_id(1)
    ch = tl.program_id(2)

    ow = ow_block * BLOCK + tl.arange(0, BLOCK)

    # input coords (padded by pad_t/pad_b in h, pad_l/pad_r in w)
    ih = oh - pad_t
    iw = ow - pad_l

    valid = (ih >= 0) & (ih < in_h) & (iw >= 0) & (iw < in_w)
    wmask = ow < out_w

    bias = tl.load(bias_ptr + ch)

    for b in range(0, batch):
        x = tl.load(x_ptr + (b * in_h + ih) * in_w + iw,
                    mask=valid, other=0.0)
        result = tl.exp(x) - 1.0 + bias
        tl.store(out_ptr + (b * out_h + oh) * out_w + ow, result,
                 mask=wmask)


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
            batch, in_h, in_w,
            out_h, out_w,
            pad_l, pad_r, pad_t, pad_b,
            BLOCK=BLOCK,
        )
        return out
