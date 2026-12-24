import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_hardsigmoid_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    for tile in range(pid, n_elements, num_progs * BLOCK_SIZE):
        offs = tile * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask, other=0.0)
        e1 = tl.exp(2.0 * x)
        t1 = (e1 - 1.0) / (e1 + 1.0)
        e2 = tl.exp(2.0 * t1)
        t2 = (e2 - 1.0) / (e2 + 1.0)
        result = tl.minimum(tl.maximum(t2 / 2.0 + 1.0 / 6.0, 0.0), 1.0)
        tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (256,)
        _tanh_hardsigmoid_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
