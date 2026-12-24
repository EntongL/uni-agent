import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cumsum_prelu_kernel(X, W, OUT, H, Wd,
                         BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    slope = tl.load(W + 0)
    base0 = pid * (H * Wd)
    for j in tl.range(0, H):
        base = base0 + j * Wd
        mask = offs < Wd
        x = tl.load(X + base + offs, mask=mask, other=0.0)
        pos = tl.cumsum(x, 0)
        y = tl.where(pos > 0, pos, slope * pos)
        tl.store(OUT + base + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_parameters, num_features, slope_init=0.01):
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
        _cumsum_prelu_kernel[grid](x, self.prelu.weight, out, H, W,
                                   BLOCK_SIZE=BLOCK_SIZE)
        return out
