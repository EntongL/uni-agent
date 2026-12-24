import torch
import triton
import triton.language as tl


@triton.jit
def _expm1_stack_kernel(X, Y,
                        N, C,
                        BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    base = pid * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    total = N * N * C
    mask = offs < total

    k = offs % C
    tmp = offs // C
    j = tmp % N
    i = tmp // N

    xptr = X + j * C + k
    val = tl.load(xptr, mask=mask)
    out = tl.exp(val) - 1.0
    tl.store(Y + offs, out, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size):
        super(ModelNew, self).__init__()
        self.input_size = input_size

    def forward(self, x):
        x = x.contiguous()
        N = x.shape[0]
        C = x.shape[1]
        total = N * N * C
        out = torch.empty((N, N, C), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = 128
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _expm1_stack_kernel[grid](x, out, N, C, BLOCK_SIZE=BLOCK_SIZE)
        return out
