import torch
import triton
import triton.language as tl


@triton.jit
def _digamma_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    x = tl.abs(x)
    # digamma via series: psi(x) ~ log(x) - 1/(2x) - sum_{k=1}^{K} B_{2k}/(2k x^{2k})
    # For small positive x, use recurrence psi(x) = psi(x+1) - 1/x
    result = tl.zeros([BLOCK], dtype=tl.float32)
    small = x < 8.0
    # shift small values up
    xs = x
    shift_count = tl.where(small, 1, 0)
    # iterate recurrence for small values
    for _ in range(0, 8):
        cond = (xs < 8.0)
        result = tl.where(cond, result - 1.0 / xs, result)
        xs = tl.where(cond, xs + 1.0, xs)
    # now xs >= 8, use asymptotic expansion
    inv = 1.0 / xs
    inv2 = inv * inv
    # psi(x) ~ ln(x) - 1/(2x) - 1/(12x^2) + 1/(120x^4) - 1/(252x^6) + 1/(240x^8) - 5/(660x^10) + 691/(32760x^12)
    result = result + tl.log(xs) - 0.5 * inv - (1.0 / 12.0) * inv2
    inv4 = inv2 * inv2
    result = result + (1.0 / 120.0) * inv4
    inv6 = inv4 * inv2
    result = result - (1.0 / 252.0) * inv6
    inv8 = inv4 * inv4
    result = result + (1.0 / 240.0) * inv8
    inv10 = inv8 * inv2
    result = result - (5.0 / 660.0) * inv10
    inv12 = inv8 * inv4
    result = result + (691.0 / 32760.0) * inv12
    tl.store(out_ptr + offs, result, mask=mask)


def _launch(x: torch.Tensor, out: torch.Tensor):
    n = x.numel()
    BLOCK = 256
    grid = (1,)
    _digamma_kernel[grid](x, out, n, BLOCK=BLOCK)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        _launch(x, out)
        return out
