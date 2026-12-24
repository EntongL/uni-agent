import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _eq_tanh_kernel(X, Y, Out, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)
    y = tl.load(Y + offsets, mask=mask)
    eq = (x == y).to(tl.float32)
    # tanh(eq) where eq in {0,1}
    # tanh(z) = (e^{2z} - 1) / (e^{2z} + 1)
    z = eq
    e2z = tl.exp(2.0 * z)
    res = (e2z - 1.0) / (e2z + 1.0)
    tl.store(Out + offsets, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.input_dim = input_dim

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        out = torch.empty_like(x, dtype=torch.float32)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _eq_tanh_kernel[grid](x, y, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
