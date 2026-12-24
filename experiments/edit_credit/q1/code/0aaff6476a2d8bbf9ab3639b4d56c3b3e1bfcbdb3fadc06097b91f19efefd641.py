import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _min_tan_kernel(x_ptr, out_ptr, C, H, W, BLOCK: tl.constexpr):
    # x shape: [B, C, H, W]; reduce min over dim=1 (C), keepdim -> [B, 1, H, W]
    b = tl.program_id(0)
    hw = tl.program_id(1)
    # hw indexes over H*W
    h = hw // W
    w = hw % W
    # For this (b, h, w), reduce over C
    acc = tl.full([1], float('inf'), dtype=tl.float32)
    for c0 in range(0, C, BLOCK):
        c = c0 + tl.arange(0, BLOCK)
        mask = c < C
        vals = tl.load(x_ptr + (b * C + c) * H * W + h * W + w, mask=mask, other=float('inf'))
        acc = tl.minimum(acc, tl.min(vals))
    result = tl.math.tan(acc)
    tl.store(out_ptr + (b * 1 + 0) * H * W + h * W + w, result)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        B, C, H, W = x.shape
        out = torch.empty((B, 1, H, W), dtype=x.dtype, device=x.device)
        grid = (B, H * W)
        _min_tan_kernel[grid](x, out, C, H, W, BLOCK=128)
        return out
