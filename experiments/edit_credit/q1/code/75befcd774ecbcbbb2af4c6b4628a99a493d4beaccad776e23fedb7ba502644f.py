import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isinf_kernel(X, OUT, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    xf = tl.load(X + offs).to(tl.float32)
    r = tl.abs(xf) == float("inf")
    tl.store(OUT + offs, r)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.detach(x)
        out = torch.empty_like(x, dtype=torch.bool)
        BLOCK_SIZE = 256
        grid = (x.numel() // BLOCK_SIZE,)
        _isinf_kernel[grid](x.reshape(-1), out.reshape(-1), BLOCK_SIZE=BLOCK_SIZE)
        return out
