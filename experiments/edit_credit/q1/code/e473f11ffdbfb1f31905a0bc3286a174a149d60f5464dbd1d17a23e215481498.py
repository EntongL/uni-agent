import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_sigmoid_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    total = tl.cdiv(n_elements, BLOCK_SIZE)
    for offset in range(pid * BLOCK_SIZE, total * BLOCK_SIZE, num_progs * BLOCK_SIZE):
        idx = offset * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = idx < n_elements
        x = tl.load(x_ptr + idx, mask=mask)
        # softplus: log(1 + exp(x))
        sp = tl.log(1.0 + tl.exp(x))
        # sigmoid
        out = 1.0 / (1.0 + tl.exp(-sp))
        tl.store(out_ptr + idx, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        _softplus_sigmoid_kernel[(256,)](
            x, out, n_elements,
            BLOCK_SIZE=BLOCK_SIZE,
            num_warps=4,
        )
        return out
