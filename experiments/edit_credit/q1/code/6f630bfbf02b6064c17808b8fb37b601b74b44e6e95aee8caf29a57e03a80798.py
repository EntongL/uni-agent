import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_floor_kernel(X, OUT, numel, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < numel
    x = tl.load(X + offs, mask=mask)
    # softplus(x) = log(1 + exp(x)), numerically stable via logaddexp(0, x)
    sp = tl.logaddexp(tl.zeros_like(x), x)
    fl = tl.floor(sp)
    tl.store(OUT + offs, fl, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_in = x.contiguous()
        out = torch.empty_like(x_in)
        numel = x_in.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(numel, BLOCK_SIZE),)
        _softplus_floor_kernel[grid](x_in, out, numel, BLOCK_SIZE=BLOCK_SIZE)
        return out.view(x.shape)


def get_inputs():
    return [torch.randn(64, 128)]


def get_init_inputs():
    return []
