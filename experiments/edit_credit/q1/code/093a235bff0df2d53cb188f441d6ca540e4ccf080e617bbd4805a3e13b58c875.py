import torch
import triton
import triton.language as tl


@triton.jit
def _logical_not_tril_kernel(X, Out, N, diag, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    x = tl.load(X + row * N + cols, mask=mask, other=0)
    not_x = (x == 0)
    # tril with diagonal=diag: keep elements where col - row <= diag
    keep = (cols - row) <= diag
    result = tl.where(keep, not_x, 0)
    tl.store(Out + row * N + cols, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_dim):
        super(ModelNew, self).__init__()
        self.input_dim = input_dim

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.shape[0]
        BLOCK = 128
        grid = (n,)
        _logical_not_tril_kernel[grid](x, out, n, self.input_dim, BLOCK=BLOCK)
        return out
