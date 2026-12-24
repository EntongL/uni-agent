import torch
import triton
import triton.language as tl


@triton.jit
def _digamma_cumsum_kernel(X, Out, N, BLOCK: tl.constexpr):
    # digamma psi(x) then inclusive prefix sum, entirely in f64.
    # This backend cannot cast double->float (vcast double_to_float_rintmode
    # unsupported) and its 'vbrc' op rejects a broadcast f64 scalar, so we keep
    # every value in f64 and avoid masked loads (which broadcast an f64
    # 'other'). X is pre-padded to BLOCK with 1.0; padded lanes give psi(1)=0
    # and do not change the prefix sum of the real elements.
    offs = tl.arange(0, BLOCK)
    x = tl.load(X + offs)  # f64

    # digamma via shift + asymptotic expansion (all f64):
    #   psi(x) = psi(x+K) - sum_{j=0}^{K-1} 1/(x+j)
    #   psi(z) ~ log(z) - 1/(2z) - 1/(12 z^2) + 1/(120 z^4)
    K: tl.constexpr = 12
    z = x + tl.full([BLOCK], 12.0, dtype=tl.float64)
    inv_z = 1.0 / z
    inv_z2 = inv_z * inv_z
    psi_z = tl.log(z) - 0.5 * inv_z - 0.08333333333333333 * inv_z2 + 0.008333333333333333 * inv_z2 * inv_z2
    psi = psi_z
    for j in tl.static_range(K):
        psi = psi - 1.0 / (x + j)
    c = tl.cumsum(psi, axis=0)
    tl.store(Out + offs, c)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        n = x.numel()
        BLOCK = max(16, triton.next_power_of_2(n))
        xp = torch.full((BLOCK,), 1.0, dtype=x.dtype, device=x.device)
        xp[:n] = x.reshape(-1)
        out = torch.empty_like(x)
        _digamma_cumsum_kernel[(1,)](xp, out, n, BLOCK=BLOCK)
        return out
