import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_sigmoid_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    for offset in range(pid * BLOCK, n_elements, num_progs * BLOCK):
        idx = offset + tl.arange(0, BLOCK)
        mask = idx < n_elements
        x = tl.load(x_ptr + idx, mask=mask)
        # softplus: log(1 + exp(x)), numerically stable
        sp = tl.log(1.0 + tl.exp(x))
        # sigmoid: 1 / (1 + exp(-x))
        sig = 1.0 / (1.0 + tl.exp(-sp))
        tl.store(out_ptr + idx, sig, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (256,)
        _softplus_sigmoid_kernel[grid](x, out, n_elements, BLOCK=BLOCK, num_warps=4)
        return out
