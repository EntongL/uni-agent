import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_mse_kernel(x_ptr, y_ptr, out_ptr, numel, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    y = tl.load(y_ptr + offs, mask=mask, other=0.0)
    x = tl.maximum(x, 0.0)
    diff = x - y
    sq = tl.sum(diff * diff)
    tl.atomic_add(out_ptr, sq)


@triton.jit
def _finalize_kernel(out_ptr, numel, BLOCK: tl.constexpr):
    total = tl.load(out_ptr)
    result = total / numel
    tl.store(out_ptr, result)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        numel = x.numel()
        out = torch.zeros(1, device=x.device, dtype=torch.float32)
        BLOCK = 1024
        grid = (triton.cdiv(numel, BLOCK),)
        _relu_mse_kernel[grid](x, y, out, numel, BLOCK=BLOCK)
        _finalize_kernel[(1,)](out, numel, BLOCK=1024)
        return out[0]
