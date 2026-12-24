import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isinf_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(X + offs, mask=mask)
    prod = x * 0.0
    mask_x = (x == x) & (prod != prod)
    tl.store(Y + offs, mask_x, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.detach(x)
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        n = x.numel()
        if n == 0:
            return out
        BLOCK_SIZE = 128
        x_flat = x.reshape(-1)
        out_flat = out.reshape(-1)
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _isinf_kernel[grid](x_flat, out_flat, n, BLOCK_SIZE=BLOCK_SIZE)
        return out
