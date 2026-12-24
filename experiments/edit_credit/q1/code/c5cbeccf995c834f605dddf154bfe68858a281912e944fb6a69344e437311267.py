import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad1d_sigmoid_kernel(
    x_ptr,
    out_ptr,
    C,
    W,
    out_w,
    pad_l,
    pad_r,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    total = C * out_w
    mask = offs < total
    row = offs // out_w
    col = offs % out_w
    src_col = col - pad_l
    in_mask = mask & (src_col >= 0) & (src_col < W)
    x_val = tl.load(x_ptr + row * W + src_col, mask=in_mask, other=0.0)
    y = tl.sigmoid(x_val)
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, pad_width: tuple):
        super(ModelNew, self).__init__()
        self.pad_width = tuple(pad_width)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pad_l, pad_r = self.pad_width
        C, W = x.shape
        out_w = W + pad_l + pad_r
        out = torch.empty((C, out_w), device=x.device, dtype=x.dtype)
        total = C * out_w
        BLOCK = 256
        grid = (triton.cdiv(total, BLOCK),)
        _pad1d_sigmoid_kernel[grid](
            x,
            out,
            C,
            W,
            out_w,
            pad_l,
            pad_r,
            BLOCK=BLOCK,
            num_warps=4,
        )
        return out
