import torch
import triton
import triton.language as tl


@triton.jit
def _digamma_cumsum_kernel(X, Out, N, BLOCK: tl.constexpr):
    # digamma psi(x) then inclusive prefix sum, all in f32.
    # X is pre-padded to BLOCK with 1.0 so the load needs no mask (a masked
    # load broadcasts an f64 'other' scalar, which this backend's 'vbrc'
    # op rejects). Padded lanes contribute psi(1)=0 so they do not affect the
    # prefix sum of the real elements.
    offs = tl.arange(0, BLOCK)
    x = tl.load(X + offs).to(tl.float32)

    # digamma via shift + asymptotic expansion:
    #   psi(x) = psi(x+K) - sum_{j=0}^{K-1} 1/(x+j)
    #   psi(z) ~ log(z) - 1/(2z) - 1/(12 z^2) + 1/(120 z^4)
    K: tl.constexpr = 12
    z = (x + K).to(tl.float32)
    inv_z = 1.0 / z
    inv_z2 = inv_z * inv_z
    psi_z = tl.log(z) - 0.5 * inv_z - 0.08333333333 * inv_z2 + 0.00833333333 * inv_z2 * inv_z2
    psi = psi_z
    for j in tl.static_range(K):
        psi = psi - 1.0 / (x + j)
    c = tl.cumsum(psi, axis=0)
    tl.store(Out + offs, c.to(tl.float64))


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
