import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_sigmoid_kernel(X, OUT, n_elements, BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0)
    block_idx = block_start * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    block_mask = block_idx < n_elements
    x = tl.load(X + block_idx, mask=block_mask).to(tl.float32)

    # numerically stable tanh(x): tanh(x) = sign(x) * (1 - e^{-2|x|}) / (1 + e^{-2|x|})
    ax = tl.abs(x)
    e = tl.exp(-2.0 * ax)
    tanh_pos = (1.0 - e) / (1.0 + e)
    xt = tl.where(x >= 0, tanh_pos, -tanh_pos)

    # sigmoid(xt), xt in (-1, 1)
    xsig = 1.0 / (1.0 + tl.exp(-xt))
    tl.store(OUT + block_idx, xsig, mask=block_mask)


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
