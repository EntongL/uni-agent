import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _acos_triu_kernel(x_ptr, out_ptr, N, numel, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    r = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    rmask = r < numel
    col = r % N
    row_in = (r // N) % N
    mask = rmask & (col >= row_in)
    xv = tl.load(x_ptr + r, mask=mask, other=1.0)
    one_minus = tl.sqrt(tl.maximum(0.0, 1.0 - xv * xv))
    ac = tl.atan2(one_minus, xv)
    tl.store(out_ptr + r, ac, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super().__init__()
        self.input_shape = input_shape

    def forward(self, x):
        out = torch.empty_like(x)
        N = x.shape[-1]
        numel = x.numel()
        BLOCK_SIZE = 32
        grid = ((numel + BLOCK_SIZE - 1) // BLOCK_SIZE,)
        _acos_triu_kernel[grid](x, out, N, numel, BLOCK_SIZE=BLOCK_SIZE)
        return out
