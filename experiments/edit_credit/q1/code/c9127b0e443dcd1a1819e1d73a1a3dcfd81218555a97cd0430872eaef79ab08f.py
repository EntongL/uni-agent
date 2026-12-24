import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _erf_ge_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num = tl.num_programs(0)
    for start in range(pid * BLOCK, n_elements, num * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask)
        # erf approximation
        e = tl.exp(-x * x)
        # Abramowitz-Stegun polynomial for erf
        t = 1.0 / (1.0 + 0.3275911 * tl.abs(x))
        y = t * (1.0 + t * (-1.8460508 + t * (1.8440624 + t * (-0.9816326 + t * 1.4708403))))
        e = 1.0 - y * e
        e = tl.where(x >= 0, e, -e)
        result = e >= 0
        tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (256,)
        _erf_ge_kernel[grid](x, out, n_elements, BLOCK=BLOCK)
        return out
