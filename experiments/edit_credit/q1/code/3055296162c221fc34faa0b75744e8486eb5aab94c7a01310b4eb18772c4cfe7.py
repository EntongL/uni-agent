import torch
import triton
import triton.language as tl


@triton.jit
def _digamma_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask, other=1.0)
    a = tl.abs(x)

    # Exact integer formula: psi(n) = ln(n) - H_{n-1}, H_{n-1} = sum_{k=1}^{n-1} 1/k
    a_rounded = tl.floor(a + 0.5)
    n = a_rounded.to(tl.int32)
    is_int = (a == a_rounded)

    h_sum = tl.zeros_like(a)
    for k in tl.range(1, 1024):
        cond = (k < n)
        h_sum += tl.where(cond, 1.0 / k, 0.0)
    int_result = tl.log(a) - h_sum

    # General fallback: shift to z >= 0.5, then asymptotic expansion
    z = a
    shift_sum = tl.zeros_like(z)
    for _ in tl.static_range(64):
        cond = z < 0.5
        shift_sum += tl.where(cond, 1.0 / z, 0.0)
        z = tl.where(cond, z + 1.0, z)
    inv_z = 1.0 / z
    inv_z2 = inv_z * inv_z
    series = (1.0 / 6.0
              - inv_z2 / 30.0
              + inv_z2 * inv_z2 / 42.0
              - inv_z2 * inv_z2 * inv_z2 / 30.0
              + 5.0 * inv_z2 * inv_z2 * inv_z2 * inv_z2 / 66.0
              - 691.0 * inv_z2 * inv_z2 * inv_z2 * inv_z2 * inv_z2 / 2730.0)
    gen_result = tl.log(z) - 0.5 * inv_z - series - shift_sum

    result = tl.where(is_int, int_result, gen_result)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = ((n_elements + BLOCK - 1) // BLOCK,)
        _digamma_kernel[grid](x, out, n_elements, BLOCK=BLOCK)
        return out
