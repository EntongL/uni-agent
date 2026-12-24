import torch
import triton
import triton.language as tl


@triton.jit
def _stack_expm1_kernel(xp, yp, C, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    xrow = tl.load(xp + row * C + offs)
    tl.store(yp + row * C + offs, tl.exp(xrow) - 1.0)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x):
        R, C = x.shape
        x = x.contiguous()
        y = torch.empty_like(x)
        BLOCK_SIZE = triton.next_power_of_2(C)
        _stack_expm1_kernel[(R,)](x, y, C, BLOCK_SIZE=BLOCK_SIZE)
        return y
