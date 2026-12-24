import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _any_tanh_kernel(X, Out,
                     B, K, R, C,
                     BLOCK_R: tl.constexpr, BLOCK_C: tl.constexpr):
    b = tl.program_id(0)
    r_block = tl.program_id(1)
    c_block = tl.program_id(2)

    r_start = r_block * BLOCK_R
    c_start = c_block * BLOCK_C

    rr = r_start + tl.arange(0, BLOCK_R)
    cc = c_start + tl.arange(0, BLOCK_C)

    anyval = tl.zeros((BLOCK_R, BLOCK_C), dtype=tl.int1)
    for k in tl.range(0, K):
        ptr = X + (b * K + k) * (R * C) + rr[:, None] * C + cc[None, :]
        val = tl.load(ptr)
        anyval = anyval | (val != 0)

    # tanh over float cast of bool
    y = anyval.to(tl.float32)
    y = tl.math.tanh(y)

    optr = Out + b * (R * C) + rr[:, None] * C + cc[None, :]
    tl.store(optr, y)


class ModelNew(nn.Module):
    def __init__(self, input_dim):
        super().__init__()

    def forward(self, x):
        B, K, R, C = x.shape
        out = torch.empty((B, 1, R, C), device=x.device, dtype=torch.float32)
        BLOCK_R = 16
        BLOCK_C = 16
        grid = (B, triton.cdiv(R, BLOCK_R), triton.cdiv(C, BLOCK_C))
        _any_tanh_kernel[grid](x, out, B, K, R, C,
                               BLOCK_R=BLOCK_R, BLOCK_C=BLOCK_C)
        return out
