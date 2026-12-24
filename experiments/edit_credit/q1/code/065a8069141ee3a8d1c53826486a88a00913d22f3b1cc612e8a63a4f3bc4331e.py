import torch
import triton
import triton.language as tl


@triton.jit
def _abs_digamma_kernel(X, Out, N, BLOCK: tl.constexpr, MAXQ: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    x = tl.abs(x)

    # psi(x) for x in (0, 40].
    #   y0 = x - floor(x) in [0,1),  q = floor(x) in [1, 40].
    # Base psi(y0+10) via asymptotic expansion (valid, y0+10 >= 10):
    #   psi(y0+10) ~ ln(y0+10) - 1/(2(y0+10)) - sum B2k/(2k (y0+10)^{2k})
    # Then a single forward recurrence to x:
    #   psi(x) = psi(y0+10) + sum_{k=10}^{q-1} 1/(y0+k)
    # The recurrence is one constexpr loop over k in [0, MAXQ) fully
    # unrolled; all tensors are 1-D so the local/uniform buffer is tiny.
    q = tl.floor(x).to(tl.int32)
    y0 = x - q.to(tl.float32)          # in [0,1)

    zb = y0 + 10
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
    psi = tl.log(zb) - series * inv_z

    for k in range(0, MAXQ):
        psi += tl.where(k >= 10, 1.0 / (y0 + k), 0.0)

    tl.store(Out + offs, psi, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n = x.numel()
        block = 64
        maxq = 40
        grid = (triton.cdiv(n, block),)
        _abs_digamma_kernel[grid](x, out, n, BLOCK=block, MAXQ=maxq)
        return out
