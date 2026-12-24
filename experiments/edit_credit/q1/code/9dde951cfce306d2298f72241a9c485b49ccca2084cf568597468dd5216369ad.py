import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log1p_cos_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    stride = nprog * BLOCK_SIZE
    for block_start in tl.range(pid * BLOCK_SIZE, n_elements, stride):
        offsets = block_start + tl.arange(0, BLOCK_SIZE)
        mask = offsets < n_elements
        x = tl.load(x_ptr + offsets, mask=mask)
        y = tl.cos(tl.log(x + 1.0))
        tl.store(out_ptr + offsets, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK_SIZE = 1024
        # fixed grid of 256 programs; each loops over tiles via tl.num_programs(0)
        grid = (256,)
        _log1p_cos_kernel[grid](x, out, n, BLOCK_SIZE=BLOCK_SIZE)
        return out
