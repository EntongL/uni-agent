import torch
import triton
import triton.language as tl


@triton.jit
def _logical_not_tril_kernel(X, Out, M, N, DIAG, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1)
    offs = col * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + row * N + offs, mask=mask)
    neg = x == 0
    keep = (row + DIAG) >= offs
    out = tl.where(keep, neg, 0)
    tl.store(Out + row * N + offs, out, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.input_dim = input_dim

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty_like(x)
        BLOCK_SIZE = 128
        grid = (M, triton.cdiv(N, BLOCK_SIZE))
        _logical_not_tril_kernel[grid](x, out, M, N, self.input_dim, BLOCK_SIZE=BLOCK_SIZE)
        return out
