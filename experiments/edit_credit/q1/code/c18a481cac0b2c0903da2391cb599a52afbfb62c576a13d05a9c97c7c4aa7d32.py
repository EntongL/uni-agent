import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def ge_lt_mask_kernel(x_ptr, out_ptr, n_elements, threshold1, threshold2, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    total = n_elements
    # Each program handles a strided chunk
    start = pid * BLOCK_SIZE
    # Loop with stride of num_progs * BLOCK_SIZE to cover all elements
    for i in range(start, total, num_progs * BLOCK_SIZE):
        offs = i + tl.arange(0, BLOCK_SIZE)
        mask = offs < total
        vals = tl.load(x_ptr + offs, mask=mask)
        ge_mask = vals >= threshold1
        lt_mask = vals < threshold2
        result = vals * ge_mask * lt_mask
        tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, threshold1, threshold2):
        super().__init__()
        self.threshold1 = threshold1
        self.threshold2 = threshold2

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 4096
        grid = (256,)
        ge_lt_mask_kernel[grid](x, out, n_elements, self.threshold1, self.threshold2, BLOCK_SIZE=BLOCK_SIZE)
        return out
