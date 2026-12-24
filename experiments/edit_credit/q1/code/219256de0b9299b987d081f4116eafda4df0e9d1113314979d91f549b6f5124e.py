import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flatten_softplus_kernel(x_ptr, out_ptr, numel, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    x = tl.load(x_ptr + offs, mask=mask)
    # softplus: log(1 + exp(x))
    y = tl.log(1.0 + tl.exp(x))
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        numel = x.numel()
        out = torch.empty((numel,), dtype=x.dtype, device=x.device)
        BLOCK = 1024
        grid = (triton.cdiv(numel, BLOCK),)
        _flatten_softplus_kernel[grid](x, out, numel, BLOCK=BLOCK)
        return out
