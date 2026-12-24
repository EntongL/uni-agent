import torch
import triton
import triton.language as tl


@triton.jit
def _logical_not_tril_kernel(X, Y, N, DIAG, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    # logical_not on boolean tensor
    out = tl.where(x != 0, 0, 1)
    tl.store(Y + offs, out, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.input_dim = input_dim

    def forward(self, x):
        out = torch.empty_like(x)
        N = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _logical_not_tril_kernel[grid](x, out, N, self.input_dim, BLOCK_SIZE=BLOCK_SIZE)
        return out
