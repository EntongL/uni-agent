import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad1d_sigmoid_kernel(
    x_ptr, out_ptr,
    stride_xc, stride_xw,
    stride_oc, stride_ow,
    width, out_width, pad_left,
    BLOCK: tl.constexpr,
):
    pid_c = tl.program_id(0)
    pid_w = tl.program_id(1)
    offs = pid_w * BLOCK + tl.arange(0, BLOCK)
    mask = offs < out_width
    col = offs - pad_left
    src_mask = mask & (col >= 0) & (col < width)
    vals = tl.load(
        x_ptr + pid_c * stride_xc + col * stride_xw,
        mask=src_mask, other=0.0,
    )
    vals = tl.sigmoid(vals)
    tl.store(
        out_ptr + pid_c * stride_oc + offs * stride_ow,
        vals, mask=mask,
    )


class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, pad_width: tuple):
        super(ModelNew, self).__init__()
        self.pad_left = pad_width[0]
        self.pad_right = pad_width[1]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        channels, width = x.shape
        pad_left = self.pad_left
        pad_right = self.pad_right
        out_width = width + pad_left + pad_right
        out = torch.empty((channels, out_width), device=x.device, dtype=x.dtype)
        BLOCK = 128
        grid = (channels, triton.cdiv(out_width, BLOCK))
        _pad1d_sigmoid_kernel[grid](
            x, out,
            x.stride(0), x.stride(1),
            out.stride(0), out.stride(1),
            width, out_width, pad_left,
            BLOCK=BLOCK,
        )
        return out
