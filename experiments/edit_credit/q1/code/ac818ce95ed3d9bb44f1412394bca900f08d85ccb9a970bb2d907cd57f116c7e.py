import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isinf_div_kernel(X, OUT, n_elements, BLOCK_SIZE: tl.constexpr):
    POS_INF = float("inf")
    NEG_INF = float("-inf")
    block_start = tl.program_id(0)
    offsets = block_start * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)
    xf = x.to(tl.float32)
    # IEEE equality is exact: only +inf equals +inf, only -inf equals -inf.
    inf_flag = ((xf == POS_INF) | (xf == NEG_INF)).to(tl.float32)
    y = inf_flag / 2.0
    tl.store(OUT + offsets, y.to(OUT.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 128
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _isinf_div_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
