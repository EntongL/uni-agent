import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isneginf_log_kernel(x_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    isneginf = x == float("-inf")
    # torch.isneginf -> bool -> float: 1.0 where -inf else 0.0
    bf = tl.where(isneginf, 1.0, 0.0)
    # torch.log: log(1.0)=0.0 where -inf, log(0.0)=-inf elsewhere
    y = tl.where(isneginf, 0.0, float("-inf"))
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty(x.shape, dtype=torch.float32, device=x.device)
        N = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _isneginf_log_kernel[grid](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
