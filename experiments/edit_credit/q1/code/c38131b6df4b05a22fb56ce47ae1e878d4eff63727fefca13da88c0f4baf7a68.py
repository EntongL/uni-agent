import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sign_sqrt_abs_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    num_progs = tl.num_programs(0)
    pid = tl.program_id(0)
    num_tiles = (n_elements + BLOCK - 1) // BLOCK
    tile = pid
    while tile < num_tiles:
        offs = tile * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask)
        s = tl.where(x > 0, 1.0, tl.where(x < 0, -1.0, 0.0))
        result = tl.sqrt(tl.abs(s))
        tl.store(out_ptr + offs, result, mask=mask)
        tile += num_progs


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super().__init__()
        self.input_shape = input_shape

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (256,)
        _sign_sqrt_abs_kernel[grid](x, out, n_elements, BLOCK=BLOCK)
        return out
