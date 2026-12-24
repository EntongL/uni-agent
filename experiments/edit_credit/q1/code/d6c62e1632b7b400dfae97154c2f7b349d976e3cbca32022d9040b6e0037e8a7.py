import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ge_lt_kernel(x_ptr, out_ptr, threshold1, threshold2, numel, BLOCK: tl.constexpr):
    num_progs = tl.num_programs(0)
    pid = tl.program_id(0)
    for off in range(pid * BLOCK, numel, num_progs * BLOCK):
        offs = off + tl.arange(0, BLOCK)
        mask = offs < numel
        x = tl.load(x_ptr + offs, mask=mask)
        ge_mask = x >= threshold1
        lt_mask = x < threshold2
        result = x * ge_mask.to(x.dtype) * lt_mask.to(x.dtype)
        tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, threshold1, threshold2):
        super().__init__()
        self.threshold1 = threshold1
        self.threshold2 = threshold2

    def forward(self, x):
        out = torch.empty_like(x)
        numel = x.numel()
        BLOCK = 4096
        grid = (256,)
        _ge_lt_kernel[grid](
            x, out, self.threshold1, self.threshold2, numel,
            BLOCK=BLOCK,
            num_warps=4,
        )
        return out
