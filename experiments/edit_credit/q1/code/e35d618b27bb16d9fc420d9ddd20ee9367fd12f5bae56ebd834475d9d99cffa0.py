import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _eq_tanh_kernel(X, Y, OUT, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)
    y = tl.load(Y + offsets, mask=mask)
    # torch.eq -> bool (True where equal). bool promotes to float for Tanh: True=1.0, False=0.0
    eq = (x == y).to(tl.float32)
    # tanh(eq): tanh(1.0) where equal, tanh(0.0)=0 elsewhere
    res = tl.math.tanh(eq)
    tl.store(OUT + offsets, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.input_dim = input_dim

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        out = torch.empty(x.shape, dtype=torch.float32, device=x.device)
        n_elements = x.numel()
        BLOCK_SIZE = 128
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _eq_tanh_kernel[grid](x, y, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
