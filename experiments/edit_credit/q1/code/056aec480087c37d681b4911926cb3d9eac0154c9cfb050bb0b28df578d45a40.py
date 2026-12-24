import torch
import triton
import triton.language as tl


@triton.jit
def _logical_not_tril_kernel(X, Out, N, DIAG, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1)
    offs = col * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + row * N + offs, mask=mask, other=0)
    result = (x == 0) & (row + DIAG >= offs)
    tl.store(Out + row * N + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_dim):
        super(ModelNew, self).__init__()
        self.input_dim = input_dim

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.shape[0]
        block = 128
        grid = (n, (n + block - 1) // block)
        _logical_not_tril_kernel[grid](x, out, n, self.input_dim, BLOCK=block)
        return out
