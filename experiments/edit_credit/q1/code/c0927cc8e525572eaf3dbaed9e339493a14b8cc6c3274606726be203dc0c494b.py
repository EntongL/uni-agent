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
    # psi(x) = psi(x+16) - sum_{k=0}^{15} 1/(x+k)
    csum = tl.zeros([BLOCK], dtype=tl.float32)
    xx = x
    for _ in tl.static_range(16):
        csum += 1.0 / xx
        xx = xx + 1.0
    z = xx  # z >= 17
    # psi(z) ~ log(z) - 1/(2z) - sum B_{2k}/(2k z^{2k}); use exp for 1/z.
    inv_z = tl.exp(-tl.log(z))
    inv_z2 = inv_z * inv_z
    term = (1.0 / 6.0) - (1.0 / 30.0) * inv_z2 + (1.0 / 42.0) * inv_z2 * inv_z2 \
        - (1.0 / 30.0) * inv_z2 * inv_z2 * inv_z2 + (5.0 / 66.0) * inv_z2 * inv_z2 * inv_z2 * inv_z2
    result = tl.log(z) - 0.5 * inv_z - term * inv_z2 - csum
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
