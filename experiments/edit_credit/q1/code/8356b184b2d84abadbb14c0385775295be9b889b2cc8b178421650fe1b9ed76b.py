import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gelu_sum_kernel(X, Out, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    total = tl.zeros((BLOCK,), dtype=tl.float32)
    offset = pid * BLOCK
    while offset < n_elements:
        idx = offset + tl.arange(0, BLOCK)
        mask = idx < n_elements
        x = tl.load(X + idx, mask=mask, other=0.0).to(tl.float32)
        # erf-based gelu: 0.5 * x * (1 + erf(x / sqrt(2)))
        # Abramowitz-Stegun 7.1.26 (max abs err ~1.5e-7, valid all reals)
        inv_sqrt2 = 0.70710678118654752440
        z = x * inv_sqrt2
        sign = tl.where(z >= 0, 1.0, -1.0)
        az = tl.abs(z)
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
    tl.atomic_add(Out, tl.sum(total).to(Out.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        out = torch.zeros((), device=x.device, dtype=torch.float32)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (256,)
        _gelu_sum_kernel[grid](x, out, n_elements, BLOCK=BLOCK)
        return out
