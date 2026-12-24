import torch
import triton
import triton.language as tl


@triton.jit
def _digamma_cumsum_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    # digamma via asymptotic expansion for x > 0
    # use reflection/shift to large value then asymptotic series
    # For x >= 1 we can use: psi(x) = log(x) - 1/(2x) - sum_{k=1}^{K} B_{2k}/(2k x^{2k})
    # But for small x use recurrence: psi(x+1) = psi(x) + 1/x
    # Shift x up by adding a constant until x >= 8, apply asymptotic, then step back.
    # Simple approach: use the series psi(x) = -gamma + sum_{n=0}^{inf} (1/(n+1) - 1/(n+x))
    # We compute a finite sum for accuracy.
    # Use: psi(x) = -gamma - 1/x + sum_{n=1}^{M} x/((n)(n+x))  ... not ideal.
    # Better: psi(x) = log(x) - 1/(2x) - 1/(12x^2) + 1/(120x^4) - 1/(252x^6) + 1/(240x^8) - 5/(660x^10)
    # valid for large x. For x in [1,5] shift up first.
    # Shift: psi(x) = psi(x+m) - sum_{k=0}^{m-1} 1/(x+k)
    # We shift by m=8 so x+8 >= 9, asymptotic is accurate.
    xs = x + 8.0
    # asymptotic for psi(xs)
    inv = 1.0 / xs
    inv2 = inv * inv
    psi_xs = (tl.log(xs) - 0.5 * inv
              - inv2 * (1.0 / 12.0
                        - inv2 * (1.0 / 120.0
                                  - inv2 * (1.0 / 252.0
                                            - inv2 * (1.0 / 240.0
                                                      - inv2 * (5.0 / 660.0))))))
    # step back: psi(x) = psi(x+8) - sum_{k=0}^{7} 1/(x+k)
    for k in tl.static_range(8):
        psi_xs = psi_xs - 1.0 / (x + k)
    # cumsum along the block (1D, single program covers all)
    result = tl.cumsum(psi_xs, axis=0)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        N = x.numel()
        BLOCK = max(N, 1)
        _digamma_cumsum_kernel[(1,)](x, out, N, BLOCK=BLOCK)
        return out
