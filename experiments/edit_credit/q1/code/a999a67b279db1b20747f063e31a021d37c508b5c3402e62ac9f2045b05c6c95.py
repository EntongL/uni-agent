import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_sub_kernel(X, SUB, OUT,
                     n_rows, M,
                     BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    row0 = tl.program_id(0) * BLOCK_M
    col0 = tl.program_id(1) * BLOCK_N
    rm = row0 + tl.arange(0, BLOCK_M)
    rn = col0 + tl.arange(0, BLOCK_N)
    mask_m = rm < n_rows
    mask = mask_m[:, None] & (rn[None, :] < M)
    offs = rm[:, None] * M + rn[None, :]
    x = tl.load(X + offs, mask=mask, other=0.0)
    s = tl.load(SUB + rn, mask=(rn < M), other=0.0)
    sig = tl.sigmoid(x)
    silu = x * sig
    out = silu - s[None, :]
    tl.store(OUT + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features
        self.sub = nn.Parameter(torch.randn(in_features))

    def forward(self, x):
        x = x.contiguous()
        n_rows = x.shape[0]
        M = self.in_features
        out = torch.empty_like(x)
        BLOCK_M = 16
        BLOCK_N = 64 if M <= 64 else min(triton.next_power_of_2(M), 256)
        grid = (triton.cdiv(n_rows, BLOCK_M), triton.cdiv(M, BLOCK_N))
        _silu_sub_kernel[grid](x, self.sub, out, n_rows, M,
                               BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out
