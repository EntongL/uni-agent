import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cosine_relu_kernel(x1_ptr, x2_ptr, out_ptr, N,
                        BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    base1 = x1_ptr + row * N
    base2 = x2_ptr + row * N
    a = tl.load(base1 + offs, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(base2 + offs, mask=mask, other=0.0).to(tl.float32)
    dot_ab = tl.sum(a * b)
    norm_a = tl.sqrt(tl.sum(a * a))
    norm_b = tl.sqrt(tl.sum(b * b))
    denom = norm_a * norm_b
    sim = tl.where(denom != 0, dot_ab / denom, 0.0)
    out = tl.maximum(sim, 0.0)
    tl.store(out_ptr + row, out)


def _next_pow2(n):
    p = 1
    while p < n:
        p *= 2
    return p


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x1, x2):
        x1 = x1.contiguous()
        x2 = x2.contiguous()
        R, N = x1.shape
        out = torch.empty((R,), device=x1.device, dtype=torch.float32)
        BLOCK_SIZE = _next_pow2(N)
        _cosine_relu_kernel[(R,)](x1, x2, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
