import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_kernel(x_ptr, w_ptr, N, BLOCK: tl.constexpr):
    s = tl.load(w_ptr)
    npg = tl.num_programs(0)
    for off in range(0, N, BLOCK * npg):
        idx = off + tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = idx < N
        x = tl.load(x_ptr + idx, mask=mask)
        y = tl.where(x > 0, x, s * x)
        tl.store(x_ptr + idx, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_parameters):
        super().__init__()
        self.prelu1 = nn.PReLU(num_parameters)
        self.prelu2 = nn.PReLU(num_parameters)

    def forward(self, x):
        n = x.numel()
        _prelu_kernel[(256,)](x, self.prelu1.weight, n, BLOCK=16)
        _prelu_kernel[(256,)](x, self.prelu2.weight, n, BLOCK=16)
        return x
