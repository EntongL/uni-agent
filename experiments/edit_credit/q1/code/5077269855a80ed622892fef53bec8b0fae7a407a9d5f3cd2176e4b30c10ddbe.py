import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gelu_sum_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    # Single program reduces the whole tensor in fp64 for accuracy:
    # exact GELU (0.5*x*(1+erf(x/sqrt(2)))) matching F.gelu default.
    acc = tl.zeros((BLOCK,), dtype=tl.float64)
    for offset in range(0, n_elements, BLOCK):
        offs = offset + tl.arange(0, BLOCK)
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float64)
        gelu = 0.5 * x * (1.0 + tl.erf(x * 0.70710678118654752440084436210485))
        acc += gelu
    total = tl.sum(acc, axis=0)
    tl.store(out_ptr, total.to(tl.float32))


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        out = torch.empty((), device=x.device, dtype=torch.float32)
        n_elements = x.numel()
        BLOCK = 1024
        _gelu_sum_kernel[(1,)](x, out, n_elements, BLOCK=BLOCK, num_warps=4)
        return out
