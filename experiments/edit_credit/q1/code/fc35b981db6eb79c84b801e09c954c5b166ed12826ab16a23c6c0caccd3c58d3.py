import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cumsum_softmax_batched_kernel(X, OUT,
                                   M, S,
                                   BLOCK_SIZE: tl.constexpr):
    # Batched interpretation: x has logical shape [M, S]; reduce over dim=1
    # (the M axis) then softmax, broadcasting the S-length result to all M.
    c = tl.program_id(0)
    rows = tl.arange(0, BLOCK_SIZE)
    rmask = rows < M
    base = X + c * M * S
    col = tl.load(base + rows * S + c, mask=rmask, other=0.0).to(tl.float32)
    cs = tl.cumsum(col, axis=0)

    cs_max = tl.max(cs, axis=0)
    exp = tl.exp(cs - cs_max)
    denom = tl.sum(exp, axis=0)
    w = exp / denom  # S-length broadcast vector

    r2 = tl.arange(0, BLOCK_SIZE)
    s2 = tl.arange(0, BLOCK_SIZE)
    m2 = (r2[:, None] < M) & (s2[None, :] < S)
    vals = tl.load(base + r2[:, None] * S + s2[None, :], mask=m2, other=0.0)
    tl.store(OUT + r2[:, None] * S + s2[None, :], w[s2][None, :].to(vals.dtype), mask=m2)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        if x.dim() == 3:
            B, M, S = x.shape
            BLOCK_SIZE = triton.next_power_of_2(M)
            _cumsum_softmax_batched_kernel[(S,)](x, out, M, S, BLOCK_SIZE=BLOCK_SIZE)
        else:
            B, S = x.shape
            BLOCK_SIZE = triton.next_power_of_2(S)
            # 2-D fallback: within-row cumsum + softmax.
            _row_kernel[(B,)](x, out, S, BLOCK_SIZE=BLOCK_SIZE)
        return out


@triton.jit
def _row_kernel(X, OUT, S, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < S
    vals = tl.load(X + row * S + offs, mask=mask, other=0.0).to(tl.float32)
    cs = tl.cumsum(vals, axis=0)
    cs_max = tl.max(cs, axis=0)
    exp = tl.exp(cs - cs_max)
    denom = tl.sum(exp, axis=0)
    tl.store(OUT + row * S + offs, (exp / denom).to(vals.dtype), mask=mask)
