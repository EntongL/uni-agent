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
    pid = tl.program_id(0)
    row = pid * BLOCK + tl.arange(0, BLOCK)
    col = tl.arange(0, BLOCK)
    rmask = row < M
    cmask = col < N
    mask = rmask[:, None] & cmask[None, :]

    # rolled column j holds x[:, j - stride]; zero where j - stride out of range
    src = col - stride
    valid = (src >= 0) & (src < N)
    keep = mask & valid[None, :]
    vals = tl.load(x_ptr + row[:, None] * N + src[None, :], mask=keep, other=0.0)
    # upper-triangular mask: zero where col - row < diagonal
    keep = mask & ((col[None, :] - row[:, None]) >= diagonal)
    vals = tl.where(keep, vals, 0.0)
    tl.store(out_ptr + row[:, None] * N + col[None, :], vals, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, in_channels, stride, diagonal):
        super().__init__()
        self.stride = stride
        self.diagonal = diagonal

    def forward(self, x):
        out = torch.empty_like(x)
        shape = x.shape
        N = shape[-1]
        M = x.numel() // N
        BLOCK = triton.next_power_of_2(max(N, 1))
        grid = (triton.cdiv(M, BLOCK),)
        _triu_roll_kernel[grid](
            x,
            out,
            M,
            N,
            self.stride,
            self.diagonal,
            BLOCK=BLOCK,
        )
        return out
