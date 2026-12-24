import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log_exp_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(X + offs, mask=mask)
    # Keep the actual operator: log then exp, do not collapse to identity.
    y = tl.exp(tl.log(x))
    tl.store(Y + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        y = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _log_exp_kernel[grid](x, y, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return y


def get_inputs():
    x = torch.tensor([1.0, 2.0, 3.0])
    return [x]


def get_init_inputs():
    return []
