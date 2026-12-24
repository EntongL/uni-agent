import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log1p_cos_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    npg = tl.num_programs(0)
    block_start = pid * BLOCK_SIZE
    for off in range(block_start, n_elements, npg * BLOCK_SIZE):
        mask = off < n_elements
        x = tl.load(x_ptr + off, mask=mask)
        y = tl.cos(tl.log(1.0 + x))
        tl.store(out_ptr + off, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        if n_elements == 0:
            return out
        x_flat = x.reshape(-1)
        out_flat = out.reshape(-1)
        BLOCK_SIZE = 1024
        grid = (256,)
        _log1p_cos_kernel[grid](x_flat, out_flat, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
