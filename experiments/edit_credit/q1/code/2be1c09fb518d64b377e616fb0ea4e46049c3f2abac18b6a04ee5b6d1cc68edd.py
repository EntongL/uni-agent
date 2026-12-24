import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_sigmoid_kernel(X, OUT, n_elements, BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0)
    block_offset = block_start * BLOCK_SIZE
    block_mask = block_offset < n_elements
    x = tl.load(X + block_offset, mask=block_mask)
    # tanh(x) = (e^{2x} - 1) / (e^{2x} + 1)
    ex2 = tl.exp(2.0 * x)
    xt = (ex2 - 1.0) / (ex2 + 1.0)
    # sigmoid(tanh(x))
    xsig = tl.sigmoid(xt)
    tl.store(OUT + block_offset, xsig, mask=block_mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid_x = triton.cdiv(n_elements, BLOCK_SIZE)
        _tanh_sigmoid_kernel[(grid_x, 1, 1)](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
