import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sigmoid_add_kernel(X, W, OUT, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(X + offs, mask=mask)
    w = tl.load(W + offs, mask=mask)
    sig = tl.sigmoid(x)
    out = sig + w
    tl.store(OUT + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        weight = weight.contiguous()
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _sigmoid_add_kernel[grid](x, weight, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
