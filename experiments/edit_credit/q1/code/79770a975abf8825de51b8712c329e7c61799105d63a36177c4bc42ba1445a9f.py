import torch
import torch.nn as nn
import triton
import triton.language as tl


# GELU tanh approximation (matches torch NPU F.gelu for sign(x) inputs):
#   gelu(x) = 0.5 * x * (1 + tanh(k * (x + 0.044715 * x^3)))
#   k = sqrt(2/pi) = 0.7978845608028654
@triton.jit
def _sign_gelu_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)
    s = tl.where(x > 0, 1.0, tl.where(x < 0, -1.0, 0.0))
    k = 0.7978845608028654
    a = 0.044715
    inner = s + a * s * s * s
    t = tl.math.tanh(k * inner)
    out = 0.5 * s * (1.0 + t)
    tl.store(Y + offsets, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        y = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _sign_gelu_kernel[grid](x, y, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return y
