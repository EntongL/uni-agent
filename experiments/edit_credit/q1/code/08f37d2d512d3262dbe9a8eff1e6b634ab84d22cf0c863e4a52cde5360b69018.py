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
    # Everything is 1-D / scalar: the recurrence is a for-loop over the
    # constexpr range [0, MAXM) which the compiler fully unrolls, so each
    # term is an independent scalar temp.  No 2-D tensor and no data-
    # dependent loop, so the local/uniform buffer stays tiny.
    q = tl.floor(x).to(tl.int32)
    f = x - q.to(tl.float32)
    y0 = 1.0 - f
    m = q
    m = tl.where(y0 < 1.0, m + 1, m)
    y = y0 + m.to(tl.float32)

    # Guard against the reflection singularity at integer x: float32
    # round-off can push y just below an integer, making sin(pi*y) ~ 1e-8
    # and the pi/sin term ~1e8.  Snap y to the exact integer whenever it is
    # within half an ulp of one, so sin(pi*y) is exactly 0 there.
    yr = tl.round(y)
    y = tl.where(tl.abs(y - yr) <= tl.finfo(tl.float32).eps * yr, yr, y)

    S = tl.zeros([BLOCK], dtype=tl.float32)
    for k in range(0, MAXM):
        S += tl.where(m > k, 1.0 / (y0 + k), 0.0)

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
    psi_x = psi_y0 - (3.141592653589793 / tl.sin(3.141592653589793 * y))
    tl.store(Out + offs, psi_x, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n = x.numel()
        block = 64
        maxm = 128
        grid = (triton.cdiv(n, block),)
        _abs_digamma_kernel[grid](x, out, n, BLOCK=block, MAXM=maxm)
        return out
