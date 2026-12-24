import torch
import triton
import triton.language as tl


@triton.jit
def _digamma_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    a = tl.abs(x)
    # digamma(z) for z>0 using shift + asymptotic expansion
    # digamma(z) = digamma(z+m) - sum_{k=0}^{m-1} 1/(z+k)
    m = 8
    k = tl.arange(0, 16)
    kmask = k < m
    shift_sum = tl.where(kmask[None, :], 1.0 / (a[:, None] + k[None, :]), 0.0)
    shift_sum = tl.sum(shift_sum, axis=1)
    z = a + m
    inv_z = 1.0 / z
    inv_z2 = inv_z * inv_z
    inv_z4 = inv_z2 * inv_z2
    inv_z6 = inv_z4 * inv_z2
    inv_z8 = inv_z4 * inv_z4
    inv_z10 = inv_z8 * inv_z2
    term = inv_z * 0.5
    term = term + inv_z2 * (1.0 / 12.0)
    term = term - inv_z4 * (1.0 / 120.0)
    term = term + inv_z6 * (1.0 / 252.0)
    term = term - inv_z8 * (1.0 / 240.0)
    term = term + inv_z10 * (5.0 / 660.0)
    result = tl.log(z) - term - shift_sum
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 256
        grid = (triton.cdiv(n_elements, BLOCK),)
        _digamma_kernel[grid](x, out, n_elements, BLOCK=BLOCK)
        return out
