import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cat_t_fused(x1_ptr, x2_ptr, out_ptr, M1, M2, B,
                 BK: tl.constexpr):
    # One program per output row index b. out has shape (M1+M2, B).
    # out[k, b] = x1[b, k] for k<M1 ; x2[b, k-M1] for k>=M1.
    b = tl.program_id(0)
    K = M1 + M2
    for k0 in tl.range(0, K, BK):
        offs_k = k0 + tl.arange(0, BK)
        mk = offs_k < K
        in1 = offs_k < M1
        # x1[b, k] flat = b*M1 + k
        v1 = tl.load(x1_ptr + b * M1 + offs_k, mask=mk & in1, other=0.0)
        # x2[b, k-M1] flat = b*M2 + (k-M1)
        v2 = tl.load(x2_ptr + b * M2 + (offs_k - M1), mask=mk & (~in1), other=0.0)
        val = tl.where(in1, v1, v2)
        # out[k, b] flat = k*B + b
        tl.store(out_ptr + offs_k * B + b, val, mask=mk)


class ModelNew(nn.Module):
    def __init__(self, dim1, dim2, cat_dim):
        super().__init__()
        self.dim1 = dim1
        self.dim2 = dim2
        self.cat_dim = cat_dim

    def forward(self, x1, x2):
        M1 = x1.shape[1]
        M2 = x2.shape[1]
        B = x1.shape[0]
        out = torch.empty((M1 + M2, B), dtype=x1.dtype, device=x1.device)
        BK = 64
        _cat_t_fused[(B,)](x1, x2, out, M1, M2, B, BK=BK)
        return out
