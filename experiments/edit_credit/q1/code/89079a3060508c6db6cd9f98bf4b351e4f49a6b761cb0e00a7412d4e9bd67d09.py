import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _triu_remainder_kernel(
    x_ptr,
    out_ptr,
    M, N,
    DIAG,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < (M * N)

    row = offs // N
    col = offs - row * N

    vals = tl.load(x_ptr + offs, mask=mask)

    # keep only the upper-triangular part (column index >= row index + diagonal)
    triu_mask = col >= (row + DIAG)
    vals = tl.where(triu_mask, vals, 0.0)

    # torch.remainder(x, 3) semantics: floor division, sign of divisor (+3)
    v = vals.to(tl.float32)
    q = tl.floor(v / 3.0).to(tl.int32)
    r = v - (q.to(tl.float32) * 3.0)

    tl.store(out_ptr + offs, r, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape, diagonal):
        super().__init__()
        self.diagonal = diagonal
        self.input_shape = input_shape

    def forward(self, x):
        x = x.contiguous()
        M = x.shape[0]
        N = x.shape[1]
        out = torch.empty_like(x)
        total = M * N
        BLOCK_SIZE = 128
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _triu_remainder_kernel[grid](x, out, M, N, self.diagonal, BLOCK_SIZE=BLOCK_SIZE)
        return out
