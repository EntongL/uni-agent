import torch
import triton
import triton.language as tl


@triton.jit
def _isneginf_tril_kernel(X, Out, M, N,
                          BM: tl.constexpr, BN: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)

    x_ptrs = X + offs_m[:, None] * N + offs_n[None, :]
    mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)

    x = tl.load(x_ptrs, mask=mask, other=0.0)

    # Detect -inf: x is negative and |x| is infinite.
    # For a finite negative x, x * x is finite positive; for -inf, x*x = +inf.
    # Simpler robust test: x < 0 and (x - x) != 0 is NaN test (not inf).
    # Use: neg_inf iff (x < 0) and not finite. Detect non-finite via x*x behavior.
    # Direct comparison with a -inf constant broadcasts correctly.
    xi = x.to(tl.float32)
    # inf detection: x*x overflows to inf only for inf/mag; but large finite also overflow.
    # Use signbit + isinf via: (x == x) is true for inf (not NaN); combine with magnitude.
    # Reliable: negative infinity satisfies (x < 0) & (x + x == x) is False... use abs compare.
    # Triton provides tl.abs; inf stays inf under abs. Test finiteness by x/x:
    #   inf/inf = NaN, finite/finite = 1. So nonfinite(nonneg) => (x/x) != 1 for inf.
    # Build isinf mask: q = x / x ; for finite q==1, for inf q is NaN, for 0 q is NaN.
    # Distinguish inf from 0/NaN by |x| > 0.
    ax = tl.abs(xi)
    # isinf: ax is greater than every finite representable we care; use ax == ax (not NaN)
    # and ax * 0.0 != 0.0  ->  inf*0 = NaN !=0 True ; finite*0=0 False ; 0*0=0 False
    isinfm = (ax * 0.0) != 0.0
    isneginf = isinfm & (xi < 0)

    tril_mask = offs_m[:, None] >= offs_n[None, :]

    res = isneginf & tril_mask
    res = tl.where(mask, res, False)

    out_ptrs = Out + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, shape):
        super().__init__()
        self.tensor = torch.nn.Parameter(torch.empty(shape))

    def forward(self, x):
        M = x.shape[0]
        N = x.shape[1]
        out = torch.empty((M, N), device=x.device, dtype=torch.bool)

        BM = 16
        BN = 16
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _isneginf_tril_kernel[grid](x, out, M, N, BM=BM, BN=BN)
        return out
