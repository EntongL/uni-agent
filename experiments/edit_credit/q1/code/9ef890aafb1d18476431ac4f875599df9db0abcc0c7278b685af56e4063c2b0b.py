import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_gelu_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(X + offs, mask=mask)
    # relu
    x = tl.maximum(x, 0.0)
    # gelu (tanh approximation, matches NPU torch F.gelu)
    KAPPA = 0.7978845608028654
    BETA = 0.044715
    inner = KAPPA * (x + BETA * x * x * x)
    x = 0.5 * x * (1.0 + tl.math.tanh(inner))
    tl.store(Y + offs, x, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        y = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _relu_gelu_kernel[grid](x, y, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return y
