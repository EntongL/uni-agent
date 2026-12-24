import torch
import triton
import triton.language as tl


@triton.jit
def _logical_not_tril_kernel(X, Out, N, diagonal, BLOCK: tl.constexpr):
    row0 = tl.program_id(0) * BLOCK
    col0 = tl.program_id(1) * BLOCK
    ridx = row0 + tl.arange(0, BLOCK)
    cidx = col0 + tl.arange(0, BLOCK)
    rmask = ridx < N
    cmask = cidx < N
    mask = rmask[:, None] & cmask[None, :]
    x = tl.load(X + ridx[:, None] * N + cidx[None, :], mask=mask, other=1)
    notx = x == 0
    keep = (ridx[:, None] - cidx[None, :]) >= diagonal
    out = tl.where(keep, notx, 0)
    tl.store(Out + ridx[:, None] * N + cidx[None, :], out, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_dim):
        super(ModelNew, self).__init__()
        self.input_dim = input_dim

    def forward(self, x):
        out = torch.empty_like(x)
        N = x.shape[0]
        BLOCK = 32
        grid = (triton.cdiv(N, BLOCK), triton.cdiv(N, BLOCK))
        _logical_not_tril_kernel[grid](x, out, N, self.input_dim, BLOCK=BLOCK)
        return out
