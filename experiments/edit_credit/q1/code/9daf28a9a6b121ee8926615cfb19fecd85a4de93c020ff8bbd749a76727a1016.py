import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sin_prelu_kernel(X, Alpha, Out, N_ELEMENTS, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N_ELEMENTS
    x = tl.load(X + offs, mask=mask)
    x = tl.sin(x)
    alpha = tl.load(Alpha)
    result = tl.where(x < 0, x * alpha, x)
    tl.store(Out + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_parameters):
        super().__init__()
        self.prelu = nn.PReLU(num_parameters=num_parameters)

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 4096
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _sin_prelu_kernel[grid](x, self.prelu.weight, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
