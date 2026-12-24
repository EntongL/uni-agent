import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad1d_sigmoid_kernel(
    x_ptr,
    out_ptr,
    x_cols,
    out_cols,
    pad_left,
    BLOCK: tl.constexpr,
):
    # Each program handles a row (channel) and loops over output columns.
    row = tl.program_id(0)
    x_row = x_ptr + row * x_cols
    out_row = out_ptr + row * out_cols

    for start in range(0, out_cols, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        mask = cols < out_cols
        src = cols - pad_left
        xmask = mask & (src >= 0) & (src < x_cols)
        vals = tl.load(x_row + src, mask=xmask, other=0.0)
        y = tl.sigmoid(vals)
        tl.store(out_row + cols, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, pad_width: tuple):
        super(ModelNew, self).__init__()
        self.pad_left = int(pad_width[0])
        self.pad_right = int(pad_width[1])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        C, W = x.shape
        out_cols = W + self.pad_left + self.pad_right
        out = torch.empty((C, out_cols), dtype=x.dtype, device=x.device)
        BLOCK = 128
        grid = (C,)
        _pad1d_sigmoid_kernel[grid](
            x,
            out,
            W,
            out_cols,
            self.pad_left,
            BLOCK=BLOCK,
            num_warps=4,
        )
        return out
