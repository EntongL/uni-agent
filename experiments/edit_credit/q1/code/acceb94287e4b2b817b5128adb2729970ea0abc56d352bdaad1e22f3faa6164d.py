import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _f2b(f):
    v = f.to(tl.uint32, bitcast=True)
    lsb = (v >> 16) & 1
    v = v + ((v >> 16) + 32000 - lsb) & (-int(v >> 31))
    return (v & 0xFFFF0000).to(tl.float32, bitcast=True)


@triton.jit
def _softmax_cos_kernel(X, Out, N_ROWS, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < N_ROWS
    xb = _f2b(tl.load(X + row * N_ROWS + cols, mask=mask, other=0.0))
    x32 = xb.to(tl.float32)
    shifted = x32 - tl.max(x32, axis=0)
    e = tl.exp(shifted)
    denom = tl.sum(e, axis=0)
    p32 = e / denom
    p = _f2b(p32)
    out = _f2b(tl.cos(p.to(tl.float32)))
    tl.store(Out + row * N_ROWS + cols, out.to(tl.bfloat16), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        width = x.shape[-1]
        rows = x.numel() // width
        xb = torch.empty(x.shape, dtype=torch.bfloat16, device=x.device)
        xb.copy_(x)
        out = torch.empty(x.shape, dtype=torch.bfloat16, device=x.device)
        grid = (rows,)
        _softmax_cos_kernel[grid](xb, out, width, BLOCK=triton.next_power_of_2(width))
        return out
