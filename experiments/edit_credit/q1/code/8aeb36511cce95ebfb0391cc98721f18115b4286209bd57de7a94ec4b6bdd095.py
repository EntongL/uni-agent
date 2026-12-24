import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cosine_relu_kernel(x1_ptr, x2_ptr, out_ptr, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < BLOCK_SIZE
    x1 = tl.load(x1_ptr + row * BLOCK_SIZE + offs, mask=mask, other=0.0).to(tl.float32)
    x2 = tl.load(x2_ptr + row * BLOCK_SIZE + offs, mask=mask, other=0.0).to(tl.float32)
    dot = tl.sum(x1 * x2, axis=0)
    norm1 = tl.sqrt(tl.sum(x1 * x1, axis=0))
    norm2 = tl.sqrt(tl.sum(x2 * x2, axis=0))
    denom = norm1 * norm2
    denom = tl.where(denom == 0, 1.0, denom)
    sim = dot / denom
    sim = tl.maximum(sim, 0.0)
    tl.store(out_ptr + row, sim)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x1, x2):
        x1 = x1.contiguous()
        x2 = x2.contiguous()
        R, C = x1.shape
        out = torch.empty((R,), device=x1.device, dtype=x1.dtype)
        BLOCK_SIZE = triton.next_power_of_2(C)
        _cosine_relu_kernel[(R,)](x1, x2, out, BLOCK_SIZE=BLOCK_SIZE)
        return out
