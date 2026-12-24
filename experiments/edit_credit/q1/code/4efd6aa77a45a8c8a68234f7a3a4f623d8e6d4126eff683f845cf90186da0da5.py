import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gelu_sum_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    # Each program computes a partial sum over a strided set of tiles,
    # then atomically adds it into the output scalar.
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    # 1/sqrt(2) computed exactly to match torch's GELU (erf) definition.
    c = 1.0 / tl.sqrt(2.0)
    total = tl.zeros((BLOCK,), dtype=x_ptr.dtype.element_ty)
    for offset in range(pid * BLOCK, n_elements, num_progs * BLOCK):
        offs = offset + tl.arange(0, BLOCK)
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask)
        # GELU (erf form): 0.5 * x * (1 + erf(x / sqrt(2)))
        gelu = 0.5 * x * (1.0 + tl.math.erf(x * c))
        total += tl.where(mask, gelu, 0.0)
    partial = tl.sum(total, axis=0)
    tl.atomic_add(out_ptr, partial)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        n_elements = x.numel()
        out = torch.zeros(1, device=x.device, dtype=x.dtype)
        BLOCK = 1024
        grid = (8,)
        _gelu_sum_kernel[grid](x, out, n_elements, BLOCK=BLOCK)
        return out[0]
