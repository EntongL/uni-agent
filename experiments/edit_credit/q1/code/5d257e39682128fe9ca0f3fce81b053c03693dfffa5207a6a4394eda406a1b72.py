import torch
import triton
import triton.language as tl


@triton.jit
def _digamma_asymptotic(z):
    # Asymptotic series for psi(z), accurate for z >= ~9:
    # psi(z) = ln(z) - 1/(2z) - sum_{k>=1} B_{2k}/(2k * z^{2k})
    # Coefficients c_k = B_{2k}/(2k):
    #  k=1:  1/12        k=2: -1/120      k=3:  1/252
    #  k=4: -1/240       k=5:  1/132      k=6: -691/32760
    #  k=7:  1/12        k=8: -3617/8160
    r = 1.0 / z
    r2 = r * r
    term = r2
    s = (1.0 / 12.0) * term
    term = term * r2
    s += (-1.0 / 120.0) * term
    term = term * r2
    s += (1.0 / 252.0) * term
    term = term * r2
    s += (-1.0 / 240.0) * term
    term = term * r2
    s += (1.0 / 132.0) * term
    term = term * r2
    s += (-691.0 / 32760.0) * term
    term = term * r2
    s += (1.0 / 12.0) * term
    term = term * r2
    s += (-3617.0 / 8160.0) * term
    return tl.log(z) - 0.5 * r - s


@triton.jit
def _digamma(x):
    # Shift x up by 8 via the recurrence psi(z) = psi(z+1) - 1/z
    # so that the argument to the asymptotic series is in [9, 12].
    z = x
    acc = 0.0
    acc -= 1.0 / z
    z = z + 1.0
    acc -= 1.0 / z
    z = z + 1.0
    acc -= 1.0 / z
    z = z + 1.0
    acc -= 1.0 / z
    z = z + 1.0
    acc -= 1.0 / z
    z = z + 1.0
    acc -= 1.0 / z
    z = z + 1.0
    acc -= 1.0 / z
    z = z + 1.0
    acc -= 1.0 / z
    z = z + 1.0
    return _digamma_asymptotic(z) + acc


@triton.jit
def _abs_digamma_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    x = tl.abs(x)
    y = _digamma(x)
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 256
        grid = ((n_elements + BLOCK - 1) // BLOCK,)
        _abs_digamma_kernel[grid](x, out, n_elements, BLOCK=BLOCK)
        return out
