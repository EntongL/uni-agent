import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cumsum_prelu_kernel(X, W, OUT,
                         C, H, Wd,
                         BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    xptr = X + pid * (H * Wd) + offs
    wptr = W + 0
    slope = tl.load(wptr)
    acc = 0.0
    for j in tl.static_range(0, H):
        base = pid * (H * Wd) + j * Wd
        mask = offs < Wd
        x = tl.load(X + base + offs, mask=mask, other=0.0)
        acc += tl.sum(x)
        pos = acc + tl.cumsum(x, 0)
        y = tl.where(pos > 0, pos, slope * pos)
        tl.store(OUT + base + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_parameters: int, num_features: int, slope_init: float = 0.01):
        super().__init__()
        self.prelu = nn.PReLU(num_parameters)
        self.slope_init = slope_init
        self.prelu.weight.data.fill_(slope_init)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        x = x.contiguous()
        out = torch.empty_like(x)
        BLOCK_SIZE = max(16, triton.next_power_of_2(W))
        grid = (B * C,)
        _cumsum_prelu_kernel[grid](x, self.prelu.weight, out, C, H, W,
                                   BLOCK_SIZE=BLOCK_SIZE)
        return out
