import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log_exp_kernel_fwd(X, Y, NUMEL, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < NUMEL
    x = tl.load(X + offs, mask=mask)
    y = tl.exp(tl.log(x))
    tl.store(Y + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = torch.empty_like(x)
        numel = x.numel()
        block = 1024
        grid = (triton.cdiv(numel, block),)
        _log_exp_kernel_fwd[grid](x, y, numel, BLOCK_SIZE=block)
        return y


def get_inputs():
    x = torch.tensor([1.0, 2.0, 3.0])
    return [x]


def get_init_inputs():
    return []
