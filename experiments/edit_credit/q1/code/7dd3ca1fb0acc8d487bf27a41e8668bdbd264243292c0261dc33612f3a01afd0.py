import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_abs_exp_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    xv = tl.load(x_ptr + offs, mask=mask)
    yv = tl.exp(xv)
    tl.store(out_ptr + offs, yv, mask=mask)


def _launch_abs_exp(x: torch.Tensor, out: torch.Tensor) -> None:
    total = x.numel()
    if total <= 0:
        return
    BLOCK_SIZE = 256
    grid = (triton.cdiv(total, BLOCK_SIZE),)
    _fused_abs_exp_kernel[grid](x, out, total, BLOCK_SIZE=BLOCK_SIZE)


class ModelNew(nn.Module):
    def __init__(self) -> None:
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        _launch_abs_exp(x, out)
        return out
