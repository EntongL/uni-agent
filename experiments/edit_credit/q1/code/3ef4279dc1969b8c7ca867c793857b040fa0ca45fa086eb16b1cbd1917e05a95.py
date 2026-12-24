import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cosine_relu_kernel(x1_ptr, x2_ptr, out_ptr, K, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < K
    a = tl.load(x1_ptr + row * K + offs, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(x2_ptr + row * K + offs, mask=mask, other=0.0).to(tl.float32)
    dot = tl.sum(a * b)
    na = tl.sqrt(tl.sum(a * a))
    nb = tl.sqrt(tl.sum(b * b))
    denom = na * nb
    denom = tl.where(denom > 0, denom, 1.0)
    sim = dot / denom
    out = tl.maximum(sim, 0.0)
    tl.store(out_ptr + row, out)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x1, x2):
        x1 = x1.contiguous()
        x2 = x2.contiguous()
        N, K = x1.shape
        out = torch.empty(N, device=x1.device, dtype=x1.dtype)
        BLOCK_SIZE = triton.next_power_of_2(K)
        _cosine_relu_kernel[(N,)](x1, x2, out, K, BLOCK_SIZE=BLOCK_SIZE)
        return out
