import torch
import triton
import triton.language as tl


@triton.jit
def _abs_digamma_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    x = tl.abs(x)
    # digamma via series + asymptotic expansion
    # shift small x up using digamma(x+1) = digamma(x) + 1/x
    result = tl.zeros([BLOCK], dtype=tl.float32)
    # handle x == 0 (digamma(0) = -inf)
    zero_mask = x == 0
    x_safe = tl.where(zero_mask, 1.0, x)
    shift = 0
    # shift until x >= 8
    while tl.min(x_safe) < 8.0:
        result = result + 1.0 / x_safe
        x_safe = x_safe + 1.0
        shift = shift + 1
    # asymptotic expansion for digamma(z) for large z
    inv = 1.0 / x_safe
    inv2 = inv * inv
    # digamma(z) ~ ln(z) - 1/(2z) - sum B_{2k}/(2k z^{2k})
    poly = (inv2 * (1.0 / 12.0
                    - inv2 * (1.0 / 120.0
                             + inv2 * (1.0 / 252.0
                                      - inv2 * (1.0 / 240.0
                                               + inv2 * (5.0 / 660.0
                                                        - inv2 * (691.0 / 32760.0))))))))
    result = result + tl.log(x_safe) - 0.5 * inv - poly
    result = tl.where(zero_mask, float('-inf'), result)
    tl.store(out_ptr + offs, result, mask=mask)


def _launch(x, out):
    n = x.numel()
    BLOCK = 256
    grid = (triton.cdiv(n, BLOCK),)
    _abs_digamma_kernel[grid](x, out, n, BLOCK=BLOCK)
    return out


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        _launch(x, out)
        return out
