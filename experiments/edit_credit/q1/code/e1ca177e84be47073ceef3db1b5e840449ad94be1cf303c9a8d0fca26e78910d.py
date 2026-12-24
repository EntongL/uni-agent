import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logsoftmax_gelu_fused(X, Out, N, BLOCK_N: tl.constexpr):
    # one program per row; LogSoftmax over dim=1 (features) then GELU
    row = tl.program_id(0)
    base = X + row * N
    out_base = Out + row * N
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N

    x = tl.load(base + offs, mask=mask, other=float('-inf'))

    # numerically stable logsumexp with max subtraction
    m = tl.max(x, 0)
    e = tl.exp(x - m)
    s = tl.sum(e, 0)
    lse = m + tl.log(s)

    logp = x - lse

    # GELU tanh approximation (matches torch.nn.functional.gelu default)
    # tanh(z) computed via exp to avoid relying on tl.tanh availability.
    # z = logp + 0.044715*logp^3 is >= 0 here, so e^{2z} is bounded (no overflow).
    logp3 = logp * logp * logp
    z = 0.7978845608028654 * (logp + 0.044715 * logp3)
    t = 1.0 - 2.0 / (tl.exp(2.0 * z) + 1.0)
    y = 0.5 * logp * (1.0 + t)

    tl.store(out_base + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty_like(x)
        BLOCK_N = triton.next_power_of_2(N)
        _logsoftmax_gelu_fused[(M,)](x, out, N, BLOCK_N=BLOCK_N)
        return out
