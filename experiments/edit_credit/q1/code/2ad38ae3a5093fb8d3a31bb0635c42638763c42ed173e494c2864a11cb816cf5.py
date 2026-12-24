import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cosine_relu_kernel(x1_ptr, x2_ptr, out_ptr,
                        M, N,
                        BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = row * N
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N

    a = tl.load(x1_ptr + base + offs, mask=mask, other=0.0)
    b = tl.load(x2_ptr + base + offs, mask=mask, other=0.0)

    dot = tl.sum(a * b)
    norm_a = tl.sqrt(tl.sum(a * a))
    norm_b = tl.sqrt(tl.sum(b * b))

    denom = norm_a * norm_b
    denom = tl.where(denom == 0.0, 1.0, denom)
    sim = dot / denom
    val = tl.maximum(sim, 0.0)

    tl.store(out_ptr + row, val)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x1, x2):
        x1 = x1.contiguous()
        x2 = x2.contiguous()
        M, N = x1.shape
        out = torch.empty((M,), device=x1.device, dtype=x1.dtype)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _cosine_relu_kernel[(M,)](x1, x2, out, M, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
