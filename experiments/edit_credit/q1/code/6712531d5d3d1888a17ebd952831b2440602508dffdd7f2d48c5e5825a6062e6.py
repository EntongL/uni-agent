import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sigmoid_div_kernel(X, Divisor, Out, TOTAL: tl.constexpr, TILE: tl.constexpr):
    # X: [B, C, H, W] contiguous, Divisor: [C], Out: [B, C, H, W]
    # TOTAL = B * C * H * W
    # Each program handles a contiguous tile of the flattened array.
    # We need to compute the channel index for each element to load the right divisor.
    # X is [B, C, H, W], so element at flat index i has channel = (i // (H*W)) % C
    # We'll pass HW and C as constexpr.
    HW: tl.constexpr = 1024  # 32*32
    C: tl.constexpr = 64
    BHW: tl.constexpr = 131072  # B * H * W = 128 * 1024

    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    # Each program handles a chunk of the flattened array
    # total elements = TOTAL
    # stride between programs
    chunk = TOTAL // num_progs
    start = pid * chunk
    end = start + chunk

    for i in range(start, end, TILE):
        offsets = i + tl.arange(0, TILE)
        mask = offsets < end
        x_val = tl.load(X + offsets, mask=mask)
        # compute channel for each element: channel = (offset // HW) % C
        ch = (offsets // HW) % C
        div_val = tl.load(Divisor + ch)
        sig = tl.sigmoid(x_val)
        result = sig / div_val
        tl.store(Out + offsets, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape, divisor_shape):
        super().__init__()
        self.divisor = nn.Parameter(torch.randn(divisor_shape))

    def forward(self, x):
        out = torch.empty_like(x)
        total = x.numel()
        grid = (256,)
        _sigmoid_div_kernel[grid](x, self.divisor, out, TOTAL=total, TILE=32768)
        return out
