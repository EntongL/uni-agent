import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _erf_ge_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    for offset in range(pid * BLOCK, n_elements, nprog * BLOCK):
        idx = offset + tl.arange(0, BLOCK)
        mask = idx < n_elements
        x = tl.load(x_ptr + idx, mask=mask)
        e = tl.math.erf(x)
        res = (e >= 0).to(out_ptr.dtype.element_ty)
        tl.store(out_ptr + idx, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty(x.shape, device=x.device, dtype=torch.bool)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (256,)
        _erf_ge_kernel[grid](x, out, n_elements, BLOCK=BLOCK)
        return out
