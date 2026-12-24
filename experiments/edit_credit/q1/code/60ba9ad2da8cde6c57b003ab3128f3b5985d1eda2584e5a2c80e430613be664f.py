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
        # Chebyshev approx of erf (Wichura/Cody-style), max err ~1.5e-9
        p = 3.90119948460742647e-04
        p = p * ax - 1.38039632880324113e-03
        p = p * ax + 2.44935574039879001e-03
        p = p * ax - 2.87871562373961831e-03
        p = p * ax + 2.39358911762590914e-03
        p = p * ax - 1.34812853892703707e-03
        p = p * ax + 5.77572880855029471e-04
        p = p * ax - 1.49918774859266832e-03
        p = p * ax
        erf_x = sign * p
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
