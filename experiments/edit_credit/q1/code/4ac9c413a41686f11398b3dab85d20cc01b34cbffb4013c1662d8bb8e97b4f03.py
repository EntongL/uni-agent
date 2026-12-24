import torch
import triton
import triton.language as tl


@triton.jit
def _digamma_cumsum_kernel(X, Out, N, BLOCK: tl.constexpr):
    # digamma psi(x) then inclusive prefix sum, all in f32.
    # Backend constraints discovered:
    #   * tl.cumsum requires an f32 (or smaller) operand, not f64
    #   * in-kernel double->float cast (vcast) is unsupported
    #   * a masked load broadcasting an f64 'other' scalar trips 'vbrc'
    # So the f64<->f32 conversions happen in PyTorch; the kernel sees only f32.
    # X is pre-padded to BLOCK with 1.0 so no mask is needed; padded lanes give
    # psi(1)=0 and do not change the prefix sum of the real elements.
    offs = tl.arange(0, BLOCK)
    x = tl.load(X + offs)  # f32

    # digamma via shift + asymptotic expansion (all f32):
    #   psi(x) = psi(x+K) - sum_{j=0}^{K-1} 1/(x+j)
    #   psi(z) ~ log(z) - 1/(2z) - 1/(12 z^2) + 1/(120 z^4)
    K: tl.constexpr = 12
    z = x + 12.0
    inv_z = 1.0 / z
    inv_z2 = inv_z * inv_z
    psi_z = tl.log(z) - 0.5 * inv_z - 0.08333333333 * inv_z2 + 0.00833333333 * inv_z2 * inv_z2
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
        xf = x.reshape(-1).to(torch.float32)
        xp = torch.full((BLOCK,), 1.0, dtype=torch.float32, device=x.device)
        xp[:n] = xf
        out32 = torch.empty((BLOCK,), dtype=torch.float32, device=x.device)
        _digamma_cumsum_kernel[(1,)](xp, out32, n, BLOCK=BLOCK)
        return out32[:n].to(x.dtype).reshape(x.shape)
