import torch
import triton
import triton.language as tl


@triton.jit
def _logical_not_tril_kernel(X, Out, M, N, diagonal, BLOCK: tl.constexpr):
    row0 = tl.program_id(0) * BLOCK
    col0 = tl.program_id(1) * BLOCK
    rows = row0 + tl.arange(0, BLOCK)
    cols = col0 + tl.arange(0, BLOCK)
    mask = (rows < M) & (cols < N)
    x = tl.load(X + rows[:, None] * N + cols[None, :], mask=mask, other=1)
    notx = (x == 0).to(x.dtype)
    keep = (rows[:, None] - cols[None, :]) >= diagonal
    out = tl.where(keep, notx, 0)
    tl.store(Out + rows[:, None] * N + cols[None, :], out, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_dim):
        super(ModelNew, self).__init__()
        self.input_dim = input_dim

    def forward(self, x):
        out = torch.empty_like(x)
        M, N = x.shape
        BLOCK = 128
        grid = (triton.cdiv(M, BLOCK), triton.cdiv(N, BLOCK))
        _logical_not_tril_kernel[grid](x, out, M, N, self.input_dim, BLOCK=BLOCK)
        return out
