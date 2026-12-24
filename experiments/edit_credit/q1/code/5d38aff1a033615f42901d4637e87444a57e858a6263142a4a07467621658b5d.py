import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sign_gelu_kernel(x_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask)
    s = tl.where(x > 0, 1.0, tl.where(x < 0, -1.0, 0.0))
    # GELU (default 'none' approximation) = 0.5 * s * (1 + erf(s / sqrt(2)))
    r = s * 0.7071067811865475244008443621048490392848359375
    gelu = 0.5 * s * (1.0 + tl.math.erf(r))
    tl.store(out_ptr + offs, gelu, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        N = x.numel()
        x = x.contiguous()
        BLOCK_SIZE = 128
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _sign_gelu_kernel[grid](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
