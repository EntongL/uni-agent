import torch
import triton
import triton.language as tl


@triton.jit
def _triu_kernel(X, Out, N, diagonal, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    # keep element if col >= row + diagonal
    keep = cols >= (row + diagonal)
    vals = tl.load(X + row * N + cols, mask=mask, other=0.0)
    out = tl.where(keep & mask, vals, 0.0)
    tl.store(Out + row * N + cols, out, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, diagonal):
        super(ModelNew, self).__init__()
        self.input_size = input_size
        self.diagonal = diagonal

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.shape[0]
        grid = (n,)
        _triu_kernel[grid](x, out, n, self.diagonal, BLOCK=n)
        return out
