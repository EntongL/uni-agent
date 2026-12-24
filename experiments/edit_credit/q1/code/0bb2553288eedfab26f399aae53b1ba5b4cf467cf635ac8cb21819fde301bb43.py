import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _normalize_argmin_kernel(
    x_ptr,
    out_ptr,
    N,
    p,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    ptr = x_ptr + row * N + offs
    x = tl.load(ptr, mask=mask, other=0.0)

    # magnitude |x| via sqrt(x^2)  (x^2 == |x|^2).  No builtin used.
    # Masked lanes load 0.0 -> magnitude 0.0 -> log -inf -> dropped exactly.
    mag = tl.sqrt(x * x)
    lg = tl.log(mag)              # -inf for masked lanes

    # Max-shifted logsumexp reduction (m = max(log|x|)):
    #   sum(|x|^p) = exp(p * (m + logsumexp(log|x| - m)))
    m = tl.max(lg)
    s = tl.sum(tl.exp(lg - m))
    lgsum = m + tl.log(s)

    # Lp-norm = sum(|x|^p) ** (1/p).
    #   integer p : |x|^p = exp(p*log|x|)  (exact power reduction, cheap)
    #   float  p  : |x|^p = exp(log|x|^p)  (float pow via exp/log)
    ip = tl.cast(p, tl.int32)
    is_int = (ip == p)
    pow_int = tl.exp(p * lgsum)
    pow_float = tl.exp(tl.exp(lgsum) ** p)
    spow = tl.where(is_int, pow_int, pow_float)
    norm = tl.exp(tl.log(spow) / p)

    # normalized value; denominator is a per-row positive scalar, so argmin is
    # invariant to it.  norm is finite for any non-degenerate row, so x/norm
    # has no div-by-zero and preserves the exact ordering.
    nval = x / norm

    # argmin over dim 1 (first occurrence of the minimum, like torch.argmin)
    valid = tl.where(mask, nval, float("inf"))
    mn = tl.min(valid)
    is_min = (valid == mn) & mask
    idx = tl.where(is_min, offs, N)
    idx = tl.min(idx)

    tl.store(out_ptr + row, idx)


class ModelNew(nn.Module):
    def __init__(self, p: float):
        super().__init__()
        self.p = float(p)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        M, N = x.shape
        x = x.contiguous()
        out = torch.empty((M,), dtype=torch.int64, device=x.device)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _normalize_argmin_kernel[(M,)](x, out, N, self.p, BLOCK_SIZE=BLOCK_SIZE)
        return out
