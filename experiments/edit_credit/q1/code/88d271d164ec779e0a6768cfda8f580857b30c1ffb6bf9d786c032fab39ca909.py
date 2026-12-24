import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _hardtanh_add_kernel(XP, PP, OP, total_elems, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < total_elems
    x = tl.load(XP + offs, mask=mask)
    p = tl.load(PP)
    y = x + p
    y = tl.maximum(tl.minimum(y, 1.0), -1.0)
    tl.store(OP + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, param_value):
        super().__init__()
        self.param = nn.Parameter(torch.tensor(param_value))

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        total_elems = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total_elems, BLOCK_SIZE),)
        _hardtanh_add_kernel[grid](x, self.param, out, total_elems, BLOCK_SIZE=BLOCK_SIZE)
        return out
