import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def leaky_relu_gelu_fused_kernel(x_ptr, out_ptr, n_elem, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elem
    x = tl.load(x_ptr + offsets, mask=mask)
    # LeakyReLU with negative_slope=0.01
    lr = tl.where(x >= 0, x, 0.01 * x)
    # Exact (tanh) GELU, matching torch.nn.functional.gelu default:
    # 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 x^3)))
    C0 = 0.7978845608028653559  # sqrt(2/pi)
    C1 = 0.044715
    inner = C0 * (lr + C1 * lr * lr * lr)
    # tanh(z) = (e^{2z} - 1) / (e^{2z} + 1) via exp for numerical fidelity
    e2z = tl.exp(2.0 * inner)
    tanh_z = (e2z - 1.0) / (e2z + 1.0)
    y = 0.5 * lr * (1.0 + tanh_z)
    tl.store(out_ptr + offsets, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n_elem = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elem, BLOCK_SIZE),)
        leaky_relu_gelu_fused_kernel[(grid,)](x, out, n_elem, BLOCK_SIZE=BLOCK_SIZE)
        return out
