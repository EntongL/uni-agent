import torch
import triton
import triton.language as tl


@triton.jit
def _logical_not_tril_kernel(X, Out, M, N, diagonal, BLOCK: tl.constexpr):
    row0 = tl.program_id(0) * BLOCK
    col0 = tl.program_id(1) * BLOCK
    rows = row0 + tl.arange(0, BLOCK)
    cols = col0 + tl.arange(0, BLOCK)
    row_mask = rows < M
    col_mask = cols < N
    x = tl.load(X + rows * N + cols, mask=row_mask, other=0)
    out_row = tl.zeros([BLOCK], dtype=tl.int8)
    for c in range(0, N, BLOCK):
        ccols = c + tl.arange(0, BLOCK)
        cmask = ccols < N
        xc = tl.load(X + rows * N + ccols, mask=row_mask & cmask, other=0)
        notc = (xc == 0)
        keep = (rows[:, None] - ccols[None, :]) >= diagonal
        val = tl.where(keep, notc, False)
        tl.store(Out + rows[:, None] * N + ccols[None, :], val, mask=row_mask[:, None] & cmask[None, :])


class ModelNew(torch.nn.Module):
    def __init__(self, input_dim):
        super(ModelNew, self).__init__()
        self.input_dim = input_dim

    def forward(self, x):
        out = torch.empty_like(x)
        M, N = x.shape
        BLOCK = 128
        grid = (triton.cdiv(M, BLOCK),)
        _logical_not_tril_kernel[grid](x, out, M, N, self.input_dim, BLOCK=BLOCK)
        return out
