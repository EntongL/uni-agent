import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isinf_flat_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    # A finite value has a non-zero reciprocal; an infinite value has a
    # zero reciprocal. Zero's reciprocal is inf (non-zero), so it is not flagged.
    res = (1.0 / x) == 0.0
    tl.store(out_ptr + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _isinf_flat_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
