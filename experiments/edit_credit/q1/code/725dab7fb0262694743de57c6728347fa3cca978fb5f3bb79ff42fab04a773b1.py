import torch
import triton
import triton.language as tl


@triton.jit
def _logical_not_tril_kernel(x_ptr, out_ptr, N, d, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    i = offs // N
    j = offs % N
    x = tl.load(x_ptr + offs, mask=mask, other=0)
    result = (x == 0) & (j <= (i + d))
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_dim):
        super(ModelNew, self).__init__()
        self.input_dim = input_dim

    def forward(self, x):
        out = torch.empty_like(x)
        M, N = x.shape
        total = M * N
        BLOCK_SIZE = 128
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _logical_not_tril_kernel[grid](x, out, N, self.input_dim, BLOCK_SIZE)
        return out
