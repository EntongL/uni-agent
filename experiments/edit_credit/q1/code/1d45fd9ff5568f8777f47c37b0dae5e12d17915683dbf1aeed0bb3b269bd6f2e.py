import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sigmoid_lt_kernel(X, OUT, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)
    # sigmoid(x) < 0.5  <=>  1/(1+exp(-x)) < 0.5
    sx = 1.0 / (1.0 + tl.exp(-x))
    res = sx < 0.5
    tl.store(OUT + offsets, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        n_elements = x.numel()
        BLOCK_SIZE = 128
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _sigmoid_lt_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
