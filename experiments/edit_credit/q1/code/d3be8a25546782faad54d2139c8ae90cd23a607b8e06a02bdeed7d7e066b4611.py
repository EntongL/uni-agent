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
    # Shift up by 32 so z >= 33, then asymptotic expansion is very accurate.
    # psi(x) = psi(x+32) - sum_{k=0}^{31} 1/(x+k)
    result = tl.zeros([BLOCK], dtype=tl.float32)
    xx = x
    for _ in tl.static_range(32):
        result = result - 1.0 / xx
        xx = xx + 1.0
    z = xx  # z >= 33
    inv_z2 = 1.0 / (z * z)
    # psi(z) ~ log(z) - 1/(2z) - B2/(2 z^2) - B4/(4 z^4) - B6/(6 z^6) - B8/(8 z^8) - B10/(10 z^10)
    # B2=1/6, B4=-1/30, B6=1/42, B8=-1/30, B10=5/66
    # term_k = -B_{2k}/(2k z^{2k})
    term = (1.0 / 6.0) - (1.0 / 30.0) * inv_z2 + (1.0 / 42.0) * inv_z2 * inv_z2 \
        - (1.0 / 30.0) * inv_z2 * inv_z2 * inv_z2 + (5.0 / 66.0) * inv_z2 * inv_z2 * inv_z2 * inv_z2
    result = result + (tl.log(z) - 0.5 / z - term * inv_z2)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 256
        grid = (triton.cdiv(n_elements, BLOCK),)
        _abs_digamma_kernel[grid](x, out, n_elements, BLOCK=BLOCK)
        return out
