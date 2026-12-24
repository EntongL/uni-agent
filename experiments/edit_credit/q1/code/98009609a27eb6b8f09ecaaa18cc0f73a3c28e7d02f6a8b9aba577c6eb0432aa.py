import torch
import triton
import triton.language as tl


@triton.jit
def _expm1_kernel(X, Y, M, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    total = M * N
    mask = offs < total
    x = tl.load(X + offs, mask=mask)
    y = tl.exp(x) - 1.0
    tl.store(Y + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_shape):
        super(ModelNew, self).__init__()
        self.input_shape = input_shape

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        total = M * N
        y = torch.empty_like(x)
        BLOCK_SIZE = 128
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _expm1_kernel[grid](x, y, M, N, BLOCK_SIZE=BLOCK_SIZE)
        return y
