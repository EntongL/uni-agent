import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _hardtanh_relu_kernel(x_ptr, out_ptr, numel, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    x = tl.load(x_ptr + offs, mask=mask)
    # hardtanh default: min_val=-1, max_val=1
    x = tl.minimum(tl.maximum(x, -1.0), 1.0)
    # relu
    x = tl.maximum(x, 0.0)
    tl.store(out_ptr + offs, x, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        numel = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(numel, BLOCK),)
        _hardtanh_relu_kernel[grid](x, out, numel, BLOCK=BLOCK)
        return out
