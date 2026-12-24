import torch
import triton
import triton.language as tl


@triton.jit
def _abs_digamma_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    x = tl.abs(x)
    # digamma via recurrence: shift up by n, asymptotic, step back.
    # Use large shift so asymptotic is very accurate.
    n_shift = 20
    y = x + n_shift
    inv = 1.0 / y
    inv2 = inv * inv
    # asymptotic expansion of psi(y), many terms for accuracy
    psi = (tl.log(y)
           - 0.5 * inv
           - inv2 * (1.0 / 12.0
                     - inv2 * (1.0 / 120.0
                               - inv2 * (1.0 / 252.0
                                         - inv2 * (1.0 / 240.0
                                                   - inv2 * (5.0 / 660.0
                                                             - inv2 * (691.0 / 32760.0)))))))
    # step back: psi(x) = psi(y) - sum_{i=1}^{n_shift} 1/(x + i)
    acc = tl.zeros_like(x)
    for i in tl.range(0, n_shift):
        acc += 1.0 / (x + i + 1.0)
    psi = psi - acc
    tl.store(out_ptr + offs, psi, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 256
        grid = ((n_elements + BLOCK_SIZE - 1) // BLOCK_SIZE,)
        _abs_digamma_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
