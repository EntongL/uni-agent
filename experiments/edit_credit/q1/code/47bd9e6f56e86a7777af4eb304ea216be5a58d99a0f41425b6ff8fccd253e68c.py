import torch
import triton
import triton.language as tl


@triton.jit
def _logical_not_tril_kernel(X, Out, N, diagonal, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    rows = pid * BLOCK
    offs = rows + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs * N + tl.arange(0, N), mask=mask[:, None], other=0)
    # logical_not
    result = (x == 0)
    # tril with given diagonal: keep where col <= row + diagonal
    col = tl.arange(0, N)
    keep = col[None, :] <= (rows + tl.arange(0, BLOCK))[:, None] + diagonal
    result = tl.where(keep, result, 0)
    tl.store(Out + offs * N + tl.arange(0, N), result, mask=mask[:, None])


class ModelNew(torch.nn.Module):
    def __init__(self, input_dim):
        super(ModelNew, self).__init__()
        self.input_dim = input_dim

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.shape[0]
        BLOCK = 16
        grid = ((n + BLOCK - 1) // BLOCK,)
        _logical_not_tril_kernel[grid](x, out, n, self.input_dim, BLOCK=BLOCK)
        return out
