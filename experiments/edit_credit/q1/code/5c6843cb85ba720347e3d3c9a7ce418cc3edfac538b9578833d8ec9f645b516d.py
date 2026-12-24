import torch
import triton
import triton.language as tl


@triton.jit
def _logical_not_tril_kernel(X, Y, N, DIAG, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    col_start = tl.program_id(1) * BLOCK_SIZE
    cols = col_start + tl.arange(0, BLOCK_SIZE)
    mask = cols < N
    x = tl.load(X + row * N + cols, mask=mask, other=0)
    notx = (x == 0)
    keep = (row - cols) <= DIAG
    y = tl.where(keep, notx, 0)
    tl.store(Y + row * N + cols, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_dim):
        super(ModelNew, self).__init__()
        self.input_dim = input_dim

    def forward(self, x):
        y = torch.empty_like(x)
        N = x.shape[0]
        BLOCK_SIZE = 128
        grid = (N, triton.cdiv(N, BLOCK_SIZE))
        _logical_not_tril_kernel[grid](x, y, N, self.input_dim, BLOCK_SIZE)
        return y
