import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _avgpool1d_to1_kernel(X, OUT, W, BLOCK_W: tl.constexpr):
    row = tl.program_id(0)  # index over B*C rows
    base = row.to(tl.int64) * W
    offs = tl.arange(0, BLOCK_W)
    mask = offs < W
    x = tl.load(X + base + offs, mask=mask, other=0.0)
    mean = tl.sum(x, 0) / W
    # OUT layout: (B, C, 1, 1) -> row-major element index == row
    tl.store(OUT + row, mean)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, W = x.shape
        out = torch.empty((B, C, 1, 1), device=x.device, dtype=x.dtype)
        # choose block size as power of 2 >= W
        BLOCK_W = triton.next_power_of_2(W)
        _avgpool1d_to1_kernel[(B * C,)](x, out, W, BLOCK_W=BLOCK_W)
        return out
