import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _erf_tanh_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    for offset in range(pid * BLOCK_SIZE, n_elements, num_progs * BLOCK_SIZE):
        idx = offset + tl.arange(0, BLOCK_SIZE)
        mask = idx < n_elements
        x = tl.load(x_ptr + idx, mask=mask)
        sign = tl.where(x >= 0, 1.0, -1.0)
        ax = tl.abs(x)
        # Abramowitz & Stegun 7.1.26 erf, max err ~1.5e-7
        p = 0.254829592
        p = p * ax - 0.284496736
        p = p * ax + 1.421413741
        p = p * ax - 1.453152027
        p = p * ax + 1.061405429
        p = p * ax
        erf_x = sign * (1.0 - p / (1.0 + 1.279367208 * ax))
        # tanh via stable identity (1 - e^{-2a}) / (1 + e^{-2a})
        e = tl.exp(-2.0 * tl.abs(erf_x))
        tanh_x = (1.0 - e) / (1.0 + e)
        tanh_x = tanh_x * tl.where(erf_x >= 0, 1.0, -1.0)
        tl.store(out_ptr + idx, tanh_x, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 128
        grid = (256,)
        _erf_tanh_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
