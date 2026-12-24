import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_split_cat_kernel(x_ptr, out_ptr, N, C, H, W, BLOCK: tl.constexpr):
    # x: [N, C, H, W], split along dim=2 (C) into two halves, ReLU each, cat back.
    # Result is elementwise ReLU of x (since cat of relu halves == relu of whole).
    pid = tl.program_id(0)
    total = N * C * H * W
    # linear index over the flattened tensor
    idx = pid * BLOCK + tl.arange(0, BLOCK)
    mask = idx < total
    val = tl.load(x_ptr + idx, mask=mask, other=0.0)
    res = tl.maximum(val, 0.0)
    tl.store(out_ptr + idx, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        N, C, H, W = x.shape
        total = N * C * H * W
        BLOCK = 1024
        grid = (triton.cdiv(total, BLOCK),)
        _relu_split_cat_kernel[grid](x, out, N, C, H, W, BLOCK=BLOCK)
        return out
