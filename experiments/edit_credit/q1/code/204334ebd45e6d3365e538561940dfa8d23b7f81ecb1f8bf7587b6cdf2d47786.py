import torch
import triton
import triton.language as tl


@triton.jit
def _triu_masked_select_kernel(x_ptr, out_ptr, N, R, num_stores, BLOCK_SIZE: tl.constexpr):
    """Store x[row, col] for col >= row in row-major upper-triangular order.

    offs is the linear position within the 1-D result.  Inverse triangular
    scan recovers (row, col) for a square R x R matrix:
        col = T - offs            where T = R*(R+1)/2
        c   = (R - 1) - col
        row = (R - 1) - (c*(c+1)) // 2
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    in_block = offs < num_stores

    T = (R * (R + 1)) // 2
    col = T - offs
    c = (R - 1) - col
    row = (R - 1) - ((c * (c + 1)) // 2)
    xval = tl.load(x_ptr + row * N + col, mask=in_block)
    tl.store(out_ptr + offs, xval, mask=in_block)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        R = x.shape[0]
        N = x.shape[1]
        num_stores = R * (R + 1) // 2
        out = torch.empty((num_stores,), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = 64
        grid = (triton.cdiv(num_stores, BLOCK_SIZE),)
        _triu_masked_select_kernel[grid](x, out, N, R, num_stores, BLOCK_SIZE=BLOCK_SIZE)
        return out
