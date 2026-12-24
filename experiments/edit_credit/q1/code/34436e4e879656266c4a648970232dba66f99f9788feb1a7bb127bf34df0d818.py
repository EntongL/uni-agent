import torch
import triton
import triton.language as tl


@triton.jit
def _reshape_stack_kernel(X, Y, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    tl.store(Y + offs, x, mask=mask)
    tl.store(Y + N + offs, x, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, new_shape):
        super().__init__()
        self.new_shape = tuple(new_shape)

    def forward(self, x):
        new_shape = self.new_shape
        n = 1
        for s in new_shape:
            n = n * s
        x = x.reshape(new_shape)
        out = torch.empty((2,) + new_shape, dtype=x.dtype, device=x.device)
        N = n
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _reshape_stack_kernel[grid](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
