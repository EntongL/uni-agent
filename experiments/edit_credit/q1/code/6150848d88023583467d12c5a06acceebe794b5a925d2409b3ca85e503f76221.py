import torch
import triton
import triton.language as tl


@triton.jit
def _triu_roll_kernel(x_ptr, out_ptr, M, N, stride, diagonal, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col_start = tl.program_id(1) * BLOCK
    cols = col_start + tl.arange(0, BLOCK)
    mask = cols < N
    vals = tl.load(x_ptr + row * N + cols, mask=mask, other=0.0)
    # triu: keep element when col >= row + diagonal
    triu_mask = (cols >= row + diagonal) & mask
    vals = tl.where(triu_mask, vals, 0.0)
    # roll along dim 1: out[row, j] = x[row, (j - stride) mod N]
    src = (cols - stride) % N
    src_vals = tl.load(x_ptr + row * N + src, mask=mask, other=0.0)
    src_triu_mask = (src >= row + diagonal) & mask
    out_vals = tl.where(src_triu_mask, src_vals, 0.0)
    tl.store(out_ptr + row * N + cols, out_vals, mask=mask)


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
            x, out, M, N, self.stride, self.diagonal, BLOCK=BLOCK
        )
        return out
