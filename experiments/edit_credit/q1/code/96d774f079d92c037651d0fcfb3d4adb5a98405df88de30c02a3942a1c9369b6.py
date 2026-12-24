import torch
import triton
import triton.language as tl


@triton.jit
def _digamma_cumsum_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    # digamma via asymptotic expansion with shift
    # psi(x) = psi(x+8) - sum_{k=0}^{7} 1/(x+k)
    xs = x + 8.0
    inv = 1.0 / xs
    inv2 = inv * inv
    psi_xs = (tl.log(xs) - 0.5 * inv
              - inv2 * (1.0 / 12.0
                        - inv2 * (1.0 / 120.0
                                  - inv2 * (1.0 / 252.0
                                            - inv2 * (1.0 / 240.0
                                                      - inv2 * (5.0 / 660.0))))))
    for k in tl.static_range(8):
        psi_xs = psi_xs - 1.0 / (x + k)
    # Manual cumsum: for each position i, sum psi_xs[0..i]
    # Since BLOCK is small and fixed, we do a sequential accumulation
    # using a loop over positions
    acc = tl.zeros([BLOCK], dtype=tl.float64)
    for i in tl.static_range(BLOCK):
        # extract element i and add to all positions >= i
        elem = tl.sum(tl.where(tl.arange(0, BLOCK) == i, psi_xs, 0.0))
        acc += tl.where(tl.arange(0, BLOCK) >= i, elem, 0.0)
    tl.store(out_ptr + offs, acc, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        N = x.numel()
        BLOCK = max(N, 1)
        _digamma_cumsum_kernel[(1,)](x, out, N, BLOCK=BLOCK)
        return out
