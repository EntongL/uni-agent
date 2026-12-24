import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isinf_kernel(X, Out, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    x = tl.load(X + offs)
    xf = x.to(tl.float32)
    r = tl.abs(xf) == float("inf")
    tl.store(Out + offs, r)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.detach(x)
        out = torch.empty_like(x, dtype=torch.bool)
        n = x.numel()
        if n == 0:
            return out
        flat_x = x.reshape(-1)
        flat_out = out.reshape(-1)
        BLOCK_SIZE = 256
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _isinf_kernel[grid](flat_x, flat_out, BLOCK_SIZE=BLOCK_SIZE)
        return out
