import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isinf_kernel(X, Y, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    ax = tl.abs(x)
    # inf magnitude exceeds largest finite fp32 (~3.4e38); NaN compares false
    isinf_f = (ax > 1.7e308).to(tl.float32)
    tl.store(Y + offs, isinf_f, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.detach(x)
        x = x.contiguous()
        xf = x.to(torch.float32)
        y = torch.empty(x.shape, dtype=torch.float32, device=x.device)
        N = x.numel()
        BLOCK_SIZE = 256
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _isinf_kernel[grid](xf, y, N, BLOCK_SIZE=BLOCK_SIZE)
        return y > 0.5
