import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log_softplus_kernel(x_ptr, y_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis=0)
    num_progs = tl.num_programs(axis=0)
    for start in range(pid * BLOCK_SIZE, n_elements, num_progs * BLOCK_SIZE):
        offset = start + tl.arange(0, BLOCK_SIZE)
        mask = offset < n_elements
        x = tl.load(x_ptr + offset, mask=mask, other=0.0)
        lx = tl.log(x)
        # softplus(x) = log(1 + exp(x)), stable form
        y = tl.where(lx > 20.0, lx, tl.log(1.0 + tl.exp(lx)))
        tl.store(y_ptr + offset, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        y = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (256,)
        _log_softplus_kernel[grid](x, y, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return y
