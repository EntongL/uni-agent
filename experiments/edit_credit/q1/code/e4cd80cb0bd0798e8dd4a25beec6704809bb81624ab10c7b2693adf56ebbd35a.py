import torch
import triton
import triton.language as tl


@triton.jit
def _triu_roll_kernel(
    x_ptr,
    out_ptr,
    R,
    C,
    stride,
    diagonal,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    row = pid * BLOCK + tl.arange(0, BLOCK)
    col = tl.arange(0, BLOCK)
    rmask = row < R
    cmask = col < C
    mask = rmask[:, None] & cmask[None, :]

    # torch.roll(x, shifts=stride, dims=1) on shape (..., R, C) rolls along R
    src = (row - stride) % R
    keep = mask & ((col[None, :] - row[:, None]) >= diagonal)
    vals = tl.load(x_ptr + src[:, None] * C + col[None, :], mask=keep, other=0.0)
    tl.store(out_ptr + row[:, None] * C + col[None, :], vals, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, in_channels, stride, diagonal):
        super().__init__()
        self.stride = stride
        self.diagonal = diagonal

    def forward(self, x):
        out = torch.empty_like(x)
        shape = x.shape
        C = shape[-1]
        R = x.numel() // C
        BLOCK = triton.next_power_of_2(max(R, 1))
        grid = (triton.cdiv(R, BLOCK),)
        _triu_roll_kernel[grid](
            x,
            out,
            R,
            C,
            self.stride,
            self.diagonal,
            BLOCK=BLOCK,
        )
        return out
