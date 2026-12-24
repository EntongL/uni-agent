import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sigmoid_tanh_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0)
    block_off = block_start * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    block_mask = block_off < n_elements
    x = tl.load(X + block_off, mask=block_mask)
    xt = tl.math.tanh(x)
    # sigmoid(xt) = 1 / (1 + exp(-xt))
    yt = 1.0 / (1.0 + tl.math.exp(-xt))
    tl.store(Y + block_off, yt, mask=block_mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        y = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _sigmoid_tanh_kernel[grid](x, y, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return y
