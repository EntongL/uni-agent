import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _exp_prelu_kernel(x_ptr, w_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    block_start = pid * BLOCK_SIZE
    # Load the single PReLU scalar weight once (scalar pointer -> no mask).
    w = tl.load(w_ptr)
    for _ in range(0, (n_elements - block_start + BLOCK_SIZE - 1) // BLOCK_SIZE):
        offs = block_start + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask, other=0.0)
        y = tl.exp(x)
        y = tl.where(y > 0, y, w * y)
        tl.store(out_ptr + offs, y, mask=mask)
        block_start += num_progs * BLOCK_SIZE


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.prelu = nn.PReLU(in_features)

    def forward(self, x):
        x = x.contiguous()
        weight = self.prelu.weight
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (256,)
        _exp_prelu_kernel[grid](x, weight, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
