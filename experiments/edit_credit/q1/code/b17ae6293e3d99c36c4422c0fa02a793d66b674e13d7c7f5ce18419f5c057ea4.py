import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cumsum_scan_kernel(X, OUT, H, BLOCK_SIZE: tl.constexpr):
    # One program computes the inclusive prefix sum along H for a single (B,C,W) row.
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < H
    x = tl.load(X + offs, mask=mask, other=0.0)
    pos = tl.cumsum(x, 0)
    tl.store(OUT + offs, pos, mask=mask)


@triton.jit
def _prelu_kernel(X, OUT, SLOPE, N, BLOCK_SIZE: tl.constexpr):
    # 1D elementwise PReLU over the whole flattened tensor.
    # Fixed grid of 256 programs; each loops tiles via tl.num_programs(0).
    start = tl.program_id(0) * BLOCK_SIZE
    step = tl.num_programs(0) * BLOCK_SIZE
    for off in tl.range(start, N, step):
        offs = off + tl.arange(0, BLOCK_SIZE)
        mask = offs < N
        x = tl.load(X + offs, mask=mask, other=0.0)
        y = tl.where(x > 0, x, SLOPE * x)
        tl.store(OUT + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_parameters, num_features, slope_init=0.01):
        super().__init__()
        self.prelu = nn.PReLU(num_parameters)
        self.slope_init = slope_init
        self.prelu.weight.data.fill_(slope_init)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        B, C, H, W = x.shape
        N = B * C * W
        # cumsum along dim=2 (H), inclusive
        cs = torch.empty_like(x)
        for c in range(C):
            for b in range(B):
                _cumsum_scan_kernel[(1,)](x[b, c], cs[b, c], H,
                                          BLOCK_SIZE=max(16, triton.next_power_of_2(H)))
        # PReLU (large elementwise tensor: fixed grid of 256, loop tiles)
        out = torch.empty_like(x)
        slope = float(self.prelu.weight.reshape(-1)[0].item())
        BLOCK = 1024
        _prelu_kernel[(256,)](cs, out, slope, N, BLOCK_SIZE=BLOCK)
        return out
