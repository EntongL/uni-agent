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
    s = tl.zeros((BLOCK_K,), dtype=tl.float32)   # sum of log(|d|), mask -> 0
    signs = tl.zeros((BLOCK_K,), dtype=tl.int32)  # sign(d) for valid, 0 for mask
    for start in tl.range(0, K, BLOCK_K):
        col = start + offs
        m = col < K
        v1 = tl.load(b1 + col, mask=m, other=0.0).to(tl.float32)
        v2 = tl.load(b2 + col, mask=m, other=0.0).to(tl.float32)
        d = v1 - v2
        ad = tl.abs(d)
        ad = tl.where(m, ad, 1.0)
        s += tl.log(ad)
        signs += tl.where(m, tl.where(d < 0, 1, 0), 0)
    mag = tl.exp(tl.sum(s, 0))
    n_neg = tl.sum(signs, 0)
    sign = tl.where((n_neg % 2) == 0, 1.0, -1.0)
    tl.store(out_ptr + row, (sign * mag).to(out_ptr.dtype.element_ty))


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
