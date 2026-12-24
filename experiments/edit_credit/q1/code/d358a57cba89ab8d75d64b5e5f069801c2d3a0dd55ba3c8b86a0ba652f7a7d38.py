import torch
import torch.nn as nn
import triton
import triton.language as tl
from triton.language.extra import libdevice as tld


@triton.jit
def _acos_triu_kernel(X, OUT,
                      S, M, N,
                      BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_b = tl.program_id(0)
    pid_m = tl.program_id(1)
    pid_n = tl.program_id(2)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    # per-slice (M,N) index within batch b
    base = pid_b.to(tl.int64) * (M * N)

    row_mask = offs_m < M
    col_mask = offs_n < N
    in_dom = row_mask[:, None] & col_mask[None, :]

    # triu keeps j >= i ; strictly-lower (i > j) must be zeroed
    triu_keep = (offs_m[:, None] <= offs_n[None, :])
    store_mask = in_dom & triu_keep

    xptr = X + base + offs_m[:, None] * N + offs_n[None, :]
    # only load lanes we will store (upper-tri in-domain); others -> 0
    load_mask = store_mask
    x = tl.load(xptr, mask=load_mask, other=0.0)

    # elementwise acos via libdevice (single-arg, in-range for x in [0,1))
    xc = tl.minimum(tl.maximum(x, -1.0), 1.0)
    y = tld.acos(xc)

    optr = OUT + base + offs_m[:, None] * N + offs_n[None, :]
    tl.store(optr, y, mask=store_mask)

    # zero the strictly-lower-triangular in-domain region explicitly
    lower_mask = in_dom & (~triu_keep)
    zeros = tl.zeros((BLOCK_M, BLOCK_N), dtype=x.dtype)
    tl.store(optr, zeros, mask=lower_mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super().__init__()
        self.input_shape = input_shape

    def forward(self, x):
        x = x.contiguous()
        if x.dim() == 3:
            B, M, N = x.shape
        else:
            M, N = x.shape
            B = 1

        out = torch.empty_like(x)

        BLOCK_M = 64
        BLOCK_N = 64
        grid = (B, triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _acos_triu_kernel[grid](x, out, B, M, N,
                                BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out
