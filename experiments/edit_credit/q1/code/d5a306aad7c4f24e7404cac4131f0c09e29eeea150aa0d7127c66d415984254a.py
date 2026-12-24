import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_repeat_interleave_kernel(X, OUT, R, C, BLOCK_C: tl.constexpr):
    # One program per output row o in [0, R*2).
    o = tl.program_id(0)
    src_row = o // 2
    src_off = src_row * C
    out_off = o * C
    for start in tl.range(0, C, BLOCK_C):
        offs = start + tl.arange(0, BLOCK_C)
        mask = offs < C
        vals = tl.load(X + src_off + offs, mask=mask)
        vals = tl.maximum(vals, 0.0)
        tl.store(OUT + out_off + offs, vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        R, C = x.shape
        out = torch.empty((R * 2, C), dtype=x.dtype, device=x.device)
        BLOCK_C = 128
        grid = (R * 2,)
        _relu_repeat_interleave_kernel[grid](x, out, R, C, BLOCK_C=BLOCK_C)
        return out
