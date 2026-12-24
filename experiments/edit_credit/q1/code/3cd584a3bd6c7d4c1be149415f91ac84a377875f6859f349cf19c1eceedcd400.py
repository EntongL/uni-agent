import torch
import triton
import triton.language as tl


@triton.jit
def _digamma(x: float) -> float:
    # Digamma via asymptotic expansion after recurrence shift.
    # Shift x up until x is large, then use the asymptotic series.
    result = x
    # Use recurrence: psi(x+1) = psi(x) + 1/x
    # We want psi(x). Shift up to a large value, compute, then shift back.
    shifted = tl.zeros([1], dtype=tl.float32)
    n = 0
    val = result
    # shift up until val > 10
    for _ in range(10):
        shifted += tl.where(val < 10.0, 1.0 / val, 0.0)
        val = tl.where(val < 10.0, val + 1.0, val)
    # Now val >= 10, use asymptotic expansion:
    # psi(val) ~ log(val) - 1/(2*val) - sum_{k=1}^{K} B_{2k} / (2k * val^{2k})
    # B2=1/6, B4=-1/30, B6=1/42, B8=-1/30, B10=5/66
    inv_val = 1.0 / val
    inv_val2 = inv_val * inv_val
    # psi(val) ~ log(val) - 1/(2val) - 1/(12 val^2) + 1/(120 val^4) - 1/(252 val^6) + 1/(240 val^8)
    psi_val = tl.log(val) - 0.5 * inv_val \
        - inv_val2 / 12.0 \
        + (inv_val2 * inv_val2) / 120.0 \
        - (inv_val2 * inv_val2 * inv_val2) / 252.0 \
        + (inv_val2 * inv_val2 * inv_val2 * inv_val2) / 240.0
    return psi_val - shifted


@triton.jit
def abs_digamma_kernel(X, Out, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask, other=0.0)
    x = tl.abs(x)
    # avoid digamma at 0 (x=0 -> abs=0, digamma(0) is -inf); keep as is
    y = _digamma(x)
    tl.store(Out + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK = 256
        grid = (triton.cdiv(n, BLOCK),)
        abs_digamma_kernel[grid](x, out, n, BLOCK=BLOCK)
        return out
