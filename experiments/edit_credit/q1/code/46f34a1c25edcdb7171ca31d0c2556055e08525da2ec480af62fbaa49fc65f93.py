import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isinf_flat_kernel(x_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask)
    ax = tl.abs(x)
    result = ax == float("inf")
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        N = x.numel()
        flat_size = 1
        for d in x.shape[1:]:
            flat_size *= d
        out = torch.empty(x.shape[0], flat_size, dtype=torch.bool, device=x.device)
        x_flat = x.view(-1)
        out_flat = out.view(-1)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _isinf_flat_kernel[grid](x_flat, out_flat, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
