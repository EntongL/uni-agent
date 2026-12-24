import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log1p_max_kernel(x_ptr, out_ptr, numel, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    x = tl.load(x_ptr + offs, mask=mask, other=-float('inf'))
    y = tl.log(x + 1)
    m = tl.max(y)
    if pid == 0:
        tl.store(out_ptr, m)


class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        numel = x.numel()
        out = torch.empty((), dtype=x.dtype, device=x.device)
        BLOCK = 1024
        grid = (triton.cdiv(numel, BLOCK),)
        _log1p_max_kernel[grid](x, out, numel, BLOCK=BLOCK)
        return out
