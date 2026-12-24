import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_log_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    for offset in range(pid * BLOCK_SIZE, n_elements, num_progs * BLOCK_SIZE):
        offs = offset + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask)
        t = tl.math.tanh(x)
        t = tl.maximum(t, 1e-6)
        y = tl.math.log(t)
        tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        _tanh_log_kernel[(256,)](
            x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE, num_warps=4
        )
        return out
