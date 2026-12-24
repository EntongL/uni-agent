import torch
import triton
import triton.language as tl


@triton.jit
def _stack_expm1_t_kernel(X, Y, M, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    total = M * N
    mask = offs < total
    # output is (N, M): output[j, i] = expm1(x[i, j])
    j = offs // M
    i = offs % M
    xval = tl.load(X + i * N + j, mask=mask)
    yval = tl.exp(xval) - 1.0
    tl.store(Y + offs, yval, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size):
        super(ModelNew, self).__init__()
        self.input_size = input_size

    def forward(self, x):
        M, N = x.shape
        out = torch.empty((N, M), device=x.device, dtype=x.dtype)
        total = M * N
        BLOCK_SIZE = 256
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _stack_expm1_t_kernel[grid](x, out, M, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
