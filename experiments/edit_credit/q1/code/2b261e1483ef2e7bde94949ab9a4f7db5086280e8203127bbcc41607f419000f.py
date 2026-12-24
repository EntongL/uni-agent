import torch
import triton
import triton.language as tl


@triton.jit
def _logical_not_tril_kernel(X, Y, M, N, DIAG, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < (M * N)
    r = offs // N
    c = offs % N
    keep = (c <= (r + DIAG)) | (mask == 0)
    x = tl.load(X + offs, mask=mask)
    out = (x == 0) & keep
    tl.store(Y + offs, out, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.input_dim = input_dim

    def forward(self, x):
        y = torch.empty_like(x)
        M, N = x.shape
        total = M * N
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _logical_not_tril_kernel[grid](x, y, M, N, self.input_dim, BLOCK_SIZE)
        return y
