import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_isneginf_kernel(x_ptr, y_ptr, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask)
    x2 = x + x
    # exp(-2x): +inf -> 0.0, -inf -> +inf, finite -> finite, nan -> nan
    em2x = tl.exp(-x2)
    den = 1.0 + em2x
    # +inf -> +inf, -inf -> 0.0, nan -> nan, finite -> finite
    sig = x / den
    silu = x * sig  # +inf -> +inf, -inf -> nan, nan -> nan, finite -> finite
    isneg = silu < 0.0
    yb = isneg.to(tl.int8)
    tl.store(y_ptr + offs, yb, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        N = x.numel()
        y = torch.empty(N, dtype=torch.bool, device=x.device)
        BLOCK_SIZE = 128
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _silu_isneginf_kernel[grid](x, y, N, BLOCK_SIZE=BLOCK_SIZE)
        return y.view(x.shape)
