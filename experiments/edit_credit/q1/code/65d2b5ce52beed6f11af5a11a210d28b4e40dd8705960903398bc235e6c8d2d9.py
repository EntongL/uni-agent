import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prod1d_kernel(x1_ptr, x2_ptr, out_ptr,
                   K, BLOCK_K: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_K)
    b1 = x1_ptr + row * K
    b2 = x2_ptr + row * K
    acc = tl.full((), 1.0, tl.float32)
    for start in tl.range(0, K, BLOCK_K):
        col = start + offs
        m = col < K
        v1 = tl.load(b1 + col, mask=m, other=0.0)
        v2 = tl.load(b2 + col, mask=m, other=0.0)
        d = (v1 - v2).to(tl.float32)
        d = tl.where(m, d, 1.0)
        acc = acc * tl.prod(d, 0)
    tl.store(out_ptr + row, acc)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x1, x2):
        x1 = x1.contiguous()
        x2 = x2.contiguous()
        M, K = x1.shape
        BLOCK_K = 128
        out = torch.empty((M,), device=x1.device, dtype=x1.dtype)
        _prod1d_kernel[(M,)](x1, x2, out, K, BLOCK_K=BLOCK_K)
        return out
