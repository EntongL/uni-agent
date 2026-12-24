import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gelu_sum_kernel(X, Out, n_elements, BLOCK: tl.constexpr):
    # Each program reduces a chunk; use atomic add into a scalar output.
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    # loop tiles across programs
    total = tl.zeros((BLOCK,), dtype=X.dtype.element_ty)
    offset = pid * BLOCK
    while offset < n_elements:
        idx = offset + tl.arange(0, BLOCK)
        mask = idx < n_elements
        x = tl.load(X + idx, mask=mask)
        # gelu (tanh approximation used by F.gelu default 'none'? default is erf)
        # F.gelu default uses erf: 0.5 * x * (1 + erf(x / sqrt(2)))
        # tl doesn't have erf; use tanh approximation which is close but not exact.
        # To match reference exactly, compute erf-based gelu.
        # erf approximation via tanh is F.gelu(approximate='tanh'). Default is 'none'.
        # We need erf. Implement erf using a polynomial approximation.
        inv_sqrt2 = 0.70710678118654752440
        z = x * inv_sqrt2
        # Abramowitz-Stegun erf approximation
        sign = tl.where(z >= 0, 1.0, -1.0)
        az = tl.abs(z)
        # polynomial for erf
        a1 = 0.254829592
        a2 = -0.284496736
        a3 = 1.421413741
        a4 = -1.453152027
        a5 = 1.061405429
        p = 0.3275911
        t = 1.0 / (1.0 + p * az)
        y = 1.0 - (((((a5 * t + a4) * t) + a3) * t + a2) * t + a1) * t * tl.exp(-az * az)
        erf_val = sign * y
        gelu = 0.5 * x * (1.0 + erf_val)
        total += gelu
        offset += num_progs * BLOCK
    tl.atomic_add(Out, tl.sum(total))


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        out = torch.zeros((), device=x.device, dtype=x.dtype)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (256,)
        _gelu_sum_kernel[grid](x, out, n_elements, BLOCK=BLOCK)
        return out
