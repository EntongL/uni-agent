import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_tanh_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)
    xr = tl.maximum(x, 0.0)
    # tanh(z) = (e^(2z) - 1) / (e^(2z) + 1)
    ex = tl.exp(2.0 * xr)
    y = (ex - 1.0) / (ex + 1.0)
    tl.store(Y + offsets, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        y = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 128
        # choose block size to cover tensor; ensure at least 1 program
        BLOCK_SIZE = min(128, triton.next_power_of_2(max(1, n_elements)))
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _relu_tanh_kernel[grid](x, y, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return y
