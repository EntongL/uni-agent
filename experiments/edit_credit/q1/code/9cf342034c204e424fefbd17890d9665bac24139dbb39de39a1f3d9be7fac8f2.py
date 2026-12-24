import torch
import triton
import triton.language as tl


@triton.jit
def _abs_digamma_kernel(X, Out, N, BLOCK: tl.constexpr, MAXM: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    x = tl.abs(x)

    # psi(x) via reflection + forward recurrence + asymptotic expansion.
    #   psi(x) = psi(1-x) - pi/sin(pi x)
    #   psi(y) = psi(y0) + sum_{k=0}^{m-1} 1/(y0+k)
    #   psi(y) ~ ln(y) - 1/(2y) - sum B2k/(2k y^{2k})
    # with y0 = 1 - frac(x) in (0,1], y = y0 + m >= 1.
    #
    # The recurrence sum is computed over a FIXED range [0, MAXM) using
    # tl.where so the compiler sees a bounded number of terms (no data-
    # dependent loop) and no large 2-D local buffer is materialised.
    q = tl.floor(x).to(tl.int32)
    f = x - q.to(tl.float32)
    y0 = 1.0 - f
    m = q
    m = tl.where(y0 < 1.0, m + 1, m)
    y = y0 + m.to(tl.float32)

    kk = tl.arange(0, MAXM)
    denom = y0[:, None] + kk.to(tl.float32)[None, :]
    S = tl.sum(tl.where(kk[None, :] < m[:, None], 1.0 / denom, 0.0), axis=1)

    inv_y = 1.0 / y
    inv_y2 = inv_y * inv_y
    series = (
        1.0 / 2.0
        + inv_y2 * (1.0 / 6.0
                    - inv_y2 * (1.0 / 30.0
                                + inv_y2 * (1.0 / 42.0
                                            - inv_y2 * (1.0 / 30.0
                                                        + inv_y2 * (5.0 / 66.0
                                                                    - inv_y2 * (691.0 / 2730.0)))))))
    psi_y0 = tl.log(y) - series * inv_y - S
    psi_x = psi_y0 - (3.141592653589793 / tl.sin(3.141592653589793 * x))
    tl.store(Out + offs, psi_x, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n = x.numel()
        block = 64
        maxm = 1024
        grid = (triton.cdiv(n, block),)
        _abs_digamma_kernel[grid](x, out, n, BLOCK=block, MAXM=maxm)
        return out
