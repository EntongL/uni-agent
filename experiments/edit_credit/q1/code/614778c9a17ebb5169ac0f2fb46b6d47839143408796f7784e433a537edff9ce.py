import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_isneginf_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(X + offs, mask=mask)

    # SiLU(x) = x * sigmoid(x)
    s = tl.sigmoid(x)
    silu = x * s

    # isneginf: True iff silu == -inf
    isneg = (silu == float("-inf"))

    tl.store(Y + offs, isneg, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        n = x.numel()
        y = torch.empty(x.shape, dtype=torch.bool, device=x.device)

        BLOCK_SIZE = 128
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _silu_isneginf_kernel[grid](x, y, n, BLOCK_SIZE=BLOCK_SIZE)
        return y
