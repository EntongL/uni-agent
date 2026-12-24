import torch
import triton
import triton.language as tl


@triton.jit
def _stack_expm1_kernel(X, Y, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    i = offs // N
    j = offs % N
    xval = tl.load(X + i * N + j, mask=mask)
    yval = tl.exp(xval) - 1.0
    tl.store(Y + offs, yval, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size):
        super(ModelNew, self).__init__()
        self.input_size = input_size

    def forward(self, x):
        M, N = x.shape
        N = N
        out = torch.empty((M, N), device=x.device, dtype=x.dtype)
        total = M * N
        BLOCK_SIZE = 256
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _stack_expm1_kernel[grid](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
