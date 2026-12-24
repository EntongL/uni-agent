import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _replication_pad1d_kernel(
    x_ptr, out_ptr,
    width, out_width, pad,
    stride_xb, stride_xc, stride_xw,
    stride_ob, stride_oc, stride_ow,
    BLOCK_SIZE: tl.constexpr,
):
    b = tl.program_id(0)
    c = tl.program_id(1)
    row0 = tl.program_id(2) * BLOCK_SIZE
    offs = row0 + tl.arange(0, BLOCK_SIZE)
    mask = offs < out_width

    # Clamp output index into the source range [0, width-1]
    src = tl.where(offs < pad, 0, tl.where(offs >= width, width - 1, offs))

    x_base = b * stride_xb + c * stride_xc
    val = tl.load(x_ptr + x_base + src * stride_xw, mask=mask)
    out_base = b * stride_ob + c * stride_oc
    tl.store(out_ptr + out_base + offs * stride_ow, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_channels, output_channels, padding_size):
        super().__init__()
        self.padding_size = padding_size

    def forward(self, x):
        pad = self.padding_size
        B, C, W = x.shape
        out_width = W + 2 * pad
        out = torch.empty((B, C, out_width), dtype=x.dtype, device=x.device)
        BLOCK_SIZE = 256
        grid = (B, C, triton.cdiv(out_width, BLOCK_SIZE))
        _replication_pad1d_kernel[grid](
            x, out, W, out_width, pad,
            x.stride(0), x.stride(1), x.stride(2),
            out.stride(0), out.stride(1), out.stride(2),
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
