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
    isinf = (x == float("inf")) | (x == float("-inf"))
    tl.store(out_ptr + offs, isinf, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        flat = x.reshape(-1)
        N = flat.numel()
        out = torch.empty(flat.shape, dtype=torch.bool, device=flat.device)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _isinf_flat_kernel[grid](flat, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
