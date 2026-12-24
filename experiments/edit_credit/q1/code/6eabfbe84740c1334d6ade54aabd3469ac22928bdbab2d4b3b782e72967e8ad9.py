import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mish(x):
    sp = tl.log(1.0 + tl.exp(x))
    return x * tl.tanh(sp)


@triton.jit
def _mish_avg_pool1d_kernel(x_ptr, out_ptr, S, BLOCK: tl.constexpr):
    b = tl.program_id(0)
    p = tl.program_id(1)
    cols = tl.arange(0, BLOCK)
    base = b * S + 2 * p * BLOCK
    off = base + cols
    a = tl.load(x_ptr + off)
    b_ = tl.load(x_ptr + off + 1)
    ma = _mish(a)
    mb = _mish(b_)
    out = (ma + mb) * 0.5
    tl.store(out_ptr + b * (S // 2) + p * BLOCK + cols, out)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        B, S = x.shape
        out = torch.empty((B, S // 2), device=x.device, dtype=x.dtype)
        BLOCK = 64
        grid = (B, (S // 2) // BLOCK)
        _mish_avg_pool1d_kernel[grid](x, out, S, BLOCK=BLOCK)
        return out
