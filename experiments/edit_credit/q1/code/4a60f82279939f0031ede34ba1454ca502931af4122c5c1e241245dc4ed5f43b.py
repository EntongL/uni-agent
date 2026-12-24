import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prod1d_kernel(x1_ptr, x2_ptr, out_ptr,
                   K, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    base1 = x1_ptr + row * K + offs
    base2 = x2_ptr + row * K + offs
    acc = tl.full((), 1.0, tl.float32)
    for start in tl.range(0, K, BLOCK_SIZE):
        col = start + offs
        m = col < K
        v1 = tl.load(base1 + start, mask=m, other=0.0)
        v2 = tl.load(base2 + start, mask=m, other=0.0)
        d = (v1 - v2).to(tl.float32)
        acc = tl.where(m, acc * d, acc)
    out_ptr + row
    tl.store(out_ptr + row, acc)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x1, x2):
        x1 = x1.contiguous()
        x2 = x2.contiguous()
        M, K = x1.shape
        out = torch.empty((M,), device=x1.device, dtype=x1.dtype)
        BLOCK_SIZE = 256
        _prod1d_kernel[(M,)](x1, x2, out, K, BLOCK_SIZE=BLOCK_SIZE)
        return out
