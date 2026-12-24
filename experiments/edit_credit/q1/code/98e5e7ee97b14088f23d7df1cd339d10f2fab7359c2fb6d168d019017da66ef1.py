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
    # digamma via asymptotic / series expansion
    # For small values, use recurrence to shift to large argument
    result = tl.zeros_like(a)
    # Use the recurrence: digamma(x) = digamma(x+n) - sum_{k=0}^{n-1} 1/(x+k)
    # Shift until a >= 8
    # Handle the shift amount per element
    shift = tl.where(a < 8.0, 8.0 - a, 0.0)
    # number of recurrence steps (integer)
    n_steps = tl.minimum(tl.where(a < 8.0, 8 - tl.floor(a), 0), 8).to(tl.int32)
    # Compute digamma of (a + n_steps) using asymptotic expansion
    z = a + n_steps.to(tl.float32)
    # Asymptotic: digamma(z) ~ ln(z) - 1/(2z) - 1/(12z^2) + 1/(120z^4) - 1/(252z^6)
    inv_z = 1.0 / z
    inv_z2 = inv_z * inv_z
    result = tl.log(z) - 0.5 * inv_z - inv_z2 / 12.0 + inv_z2 * inv_z2 / 120.0 - inv_z2 * inv_z2 * inv_z2 / 252.0
    # Subtract recurrence terms: digamma(a) = digamma(a+n) - sum_{k=0}^{n-1} 1/(a+k)
    # We need to subtract 1/(a+k) for k in 0..n_steps-1
    # Since n_steps <= 8, unroll
    k0 = tl.arange(0, 8)
    rec_mask = k0[None, :] < n_steps[:, None]
    rec_terms = tl.where(rec_mask, 1.0 / (a[:, None] + k0[None, :]), 0.0)
    result = result - tl.sum(rec_terms, axis=1)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 256
        grid = (triton.cdiv(n_elements, BLOCK),)
        _digamma_kernel[grid](x, out, n_elements, BLOCK=BLOCK)
        return out
