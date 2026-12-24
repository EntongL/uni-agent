import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _eq_tanh_kernel(X, Y, Z, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)
    y = tl.load(Y + offsets, mask=mask)
    eq = (x == y)
    # bool -> float32: True=1.0, False=0.0, then tanh
    eq_f = tl.where(eq, 1.0, 0.0)
    res = tl.math.tanh(eq_f)
    tl.store(Z + offsets, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.input_dim = input_dim

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        n_elements = x.numel()
        z = torch.empty(x.shape, dtype=torch.float32, device=x.device)
        BLOCK_SIZE = 1024
        n_blocks = triton.cdiv(n_elements, BLOCK_SIZE)
        if n_blocks <= 65535:
            grid = (n_blocks,)
        else:
            grid = (65535,)
        _eq_tanh_kernel[grid](x, y, z, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return z
