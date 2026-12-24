import torch
import triton
import triton.language as tl


@triton.jit
def _triu_roll_kernel(
    x_ptr,
    out_ptr,
    M,
    N,
    stride,
    diagonal,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    col_start = tl.program_id(1) * BLOCK
    cols = col_start + tl.arange(0, BLOCK)
    x_mask = cols < N

    # Load each element of the input row.
    x_row = tl.load(x_ptr + row * N + cols, mask=x_mask, other=0.0)

    # Upper-triangular mask: keep element when col >= row + diagonal.
    triu_mask = (cols >= row + diagonal) & x_mask
    vals = tl.where(triu_mask, x_row, 0.0)

    # torch.roll(shifts=stride, dims=1): destination column = (col + stride) mod N.
    dst = cols + stride
    dst = tl.where(dst >= N, dst - N, dst)
    out_mask = dst < N
    tl.store(out_ptr + row * N + dst, vals, mask=out_mask)


class ModelNew(torch.nn.Module):
    def __init__(self, in_channels, stride, diagonal):
        super().__init__()
        self.stride = stride
        self.diagonal = diagonal

    def forward(self, x):
        out = torch.empty_like(x)
        shape = x.shape
        if x.dim() == 1:
            M, N = 1, shape[0]
        else:
            M = x.numel() // shape[-1]
            N = shape[-1]
        BLOCK = 16
        grid = (M, triton.cdiv(N, BLOCK))
        _triu_roll_kernel[grid](
            x,
            out,
            M,
            N,
            self.stride,
            self.diagonal,
            BLOCK=BLOCK,
            num_warps=4,
        )
        return out
