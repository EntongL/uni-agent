import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_sigmoid_kernel(
    X,
    Y,
    pad_left,
    pad_right,
    in_width,
    out_width,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    row = pid // out_width
    col = pid % out_width

    src = col - pad_left
    x = tl.zeros([1], dtype=X.dtype.element_ty)
    mask = (src >= 0) & (src < in_width)
    x = tl.load(X + row * in_width + src, mask=mask, other=0.0)
    y = tl.sigmoid(x)
    tl.store(Y + row * out_width + col, y)


class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, pad_width: tuple):
        super().__init__()
        self.pad_left = int(pad_width[0])
        self.pad_right = int(pad_width[1])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        in_channels = x.shape[0]
        in_width = x.shape[1]
        out_width = in_width + self.pad_left + self.pad_right
        y = torch.empty((in_channels, out_width), dtype=x.dtype, device=x.device)

        total = in_channels * out_width
        BLOCK = 1024
        grid = (triton.cdiv(total, BLOCK),)
        # fixed grid of programs looping tiles
        _pad_sigmoid_loop[grid](
            x,
            y,
            self.pad_left,
            self.pad_right,
            in_width,
            out_width,
            total,
            BLOCK=BLOCK,
        )
        return y


@triton.jit
def _pad_sigmoid_loop(
    X,
    Y,
    pad_left,
    pad_right,
    in_width,
    out_width,
    total,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    for offset in range(pid * BLOCK, total, nprog * BLOCK):
        cols = offset + tl.arange(0, BLOCK)
        mask = cols < total
        row = cols // out_width
        col = cols % out_width
        src = col - pad_left
        xmask = mask & (src >= 0) & (src < in_width)
        x = tl.load(X + row * in_width + src, mask=xmask, other=0.0)
        y = tl.sigmoid(x)
        tl.store(Y + cols, y, mask=mask)
