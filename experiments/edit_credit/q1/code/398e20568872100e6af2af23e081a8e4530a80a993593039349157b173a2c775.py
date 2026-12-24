import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_pad1d_kernel(X, Y, M, L, BL: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.program_id(1) * BL + tl.arange(0, BL)
    in_mask = (offs >= 2) & (offs < L + 2)
    src = offs - 2
    xptr = X + row * L + src
    mask = in_mask & (src >= 0) & (src < L)
    x = tl.load(xptr, mask=mask, other=0.0)
    y = tl.maximum(x, 0.0)
    y = tl.where(mask, y, 0.0)
    tl.store(Y + row * (L + 4) + offs, y, mask=in_mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels: int):
        super().__init__()
        self.in_channels = in_channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, L = x.shape
        x = x.contiguous()
        out = torch.zeros((B, C, L + 4), device=x.device, dtype=x.dtype)
        BL = 256
        grid = (B * C, triton.cdiv(L + 4, BL))
        _relu_pad1d_kernel[grid](x, out, B * C, L, BL=BL)
        return out
