import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_min_direct(x_ptr, OUT_ptr, min_val, max_val, C, BLOCK_SIZE: tl.constexpr):
    rr = tl.program_id(0)
    cb = tl.program_id(1)
    offs_c = cb * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs_c < C
    base = rr * C + offs_c
    xv = tl.load(x_ptr + base, mask=mask)
    xv = tl.maximum(xv, min_val)   # torch.clamp lower bound
    xv = tl.minimum(xv, max_val)   # torch.clamp upper bound
    xv = tl.minimum(xv, max_val)   # torch.minimum(x, tensor(max_value)), idempotent
    tl.store(OUT_ptr + base, xv, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, min_value, max_value):
        super().__init__()
        self.min_value = min_value
        self.max_value = max_value

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        R, C = x.shape
        BLOCK_SIZE = 128
        grid = (R, triton.cdiv(C, BLOCK_SIZE))
        _clamp_min_direct[grid](x, out, float(self.min_value), float(self.max_value), C, BLOCK_SIZE=BLOCK_SIZE)
        return out
