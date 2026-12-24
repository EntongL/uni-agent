import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _erf_ge_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num = tl.num_programs(0)
    for offset in range(pid * BLOCK, n_elements, num * BLOCK):
        idx = offset + tl.arange(0, BLOCK)
        mask = idx < n_elements
        x = tl.load(x_ptr + idx, mask=mask)
        # erf via Abramowitz & Stegun 7.1.26 approximation
        sign = tl.where(x < 0, -1.0, 1.0)
        ax = tl.abs(x)
        t = 1.0 / (1.0 + 0.3275911 * ax)
        y = 1.0 - (
            ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592)
            * t
        ) * tl.exp(-(ax * ax))
        erf = sign * y
        result = tl.where(erf >= 0, 1, 0)
        tl.store(out_ptr + idx, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x, dtype=torch.bool)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (256,)
        _erf_ge_kernel[grid](x, out, n_elements, BLOCK=BLOCK)
        return out
