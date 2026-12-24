import torch
import triton
import triton.language as tl


@triton.jit
def _abs_digamma_kernel(X, Out, N, BLOCK: tl.constexpr, K: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    x = tl.abs(x)

    # psi(x) = psi(x-10) + sum_{k=0}^{9} 1/(x-10+k)      (forward recurrence)
    # with y0 = x - floor(x) in [0,1)  and  y0 + 10 >= 10.
    #
    # Base psi(y0) for y0 in [0,1):  psi(y0) = psi(y0+K) - sum_{k=0}^{K-1} 1/(y0+k)
    # where y0+K >= K and psi(y0+K) uses the asymptotic expansion
    #   psi(z) ~ ln(z) - 1/(2z) - sum B2k/(2k z^{2k}).
    #
    # All recurrence loops are over constexpr ranges (fully unrolled), and
    # every tensor is 1-D, so the local/uniform buffer stays tiny.
    q = tl.floor(x).to(tl.int32)
    y0 = x - q.to(tl.float32)          # in [0,1)

    # --- base: psi(y0+K) via asymptotic expansion, then step down by K ---
    zb = y0 + K
    inv_z = 1.0 / zb
    inv_z2 = inv_z * inv_z
    series = (
        1.0 / 2.0
        + inv_z2 * (1.0 / 6.0
                    - inv_z2 * (1.0 / 30.0
                                + inv_z2 * (1.0 / 42.0
                                            - inv_z2 * (1.0 / 30.0
                                                        + inv_z2 * (5.0 / 66.0
                                                                    - inv_z2 * (691.0 / 2730.0)))))))
    psi_zb = tl.log(zb) - series * inv_z
    psi_y0 = psi_zb
    for k in range(0, K):
        psi_y0 -= 1.0 / (y0 + k)

    # --- recurrence from y0+10 up to x:  psi(x) = psi(y0+10) + sum_{k=10}^{q-1} 1/(y0+k) ---
    psi = psi_y0
    for k in range(10, q):
        psi += 1.0 / (y0 + k)

    tl.store(Out + offs, psi, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n = x.numel()
        block = 64
        k = 40
        grid = (triton.cdiv(n, block),)
        _abs_digamma_kernel[grid](x, out, n, BLOCK=block, K=k)
        return out
