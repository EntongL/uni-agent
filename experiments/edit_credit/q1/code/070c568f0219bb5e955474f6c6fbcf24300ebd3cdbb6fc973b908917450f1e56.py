import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_sign_kernel(X, OUT, n_elements, BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0)
    block_off = block_start * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    block_mask = block_off < n_elements
    x = tl.load(X + block_off, mask=block_mask)
    xt = tl.math.tanh(x)
    sgn = tl.where(xt > 0, 1.0, tl.where(xt < 0, -1.0, 0.0))
    tl.store(OUT + block_off, sgn.to(OUT.dtype.element_ty), mask=block_mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty(x.shape, device=x.device, dtype=x.dtype)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _tanh_sign_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
