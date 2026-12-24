import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_repeat_interleave_kernel(x_ptr, out_ptr,
                                   R, C,
                                   BLOCK_C: tl.constexpr):
    # Fused  relu(x)  then  repeat_interleave(relu(x), 2, dim=0).
    #   x   : [R, C]  (source)
    #   out : [2R, C]
    #   out[2*r  , c] = relu(x[r, c])
    #   out[2*r+1, c] = relu(x[r, c])
    r = tl.program_id(0)
    b = tl.program_id(1)

    offs = b * BLOCK_C + tl.arange(0, BLOCK_C)
    mask = offs < C

    xv = tl.load(x_ptr + r * C + offs, mask=mask)
    y = tl.where(xv > 0, xv, 0.0)

    base = r * (2 * C) + offs
    tl.store(out_ptr + base, y, mask=mask)
    tl.store(out_ptr + base + C, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        x = x.contiguous()
        R, C = x.shape
        out = torch.empty((2 * R, C), device=x.device, dtype=x.dtype)
        BLOCK_C = 128
        grid = (R, triton.cdiv(C, BLOCK_C))
        _relu_repeat_interleave_kernel[grid](x, out, R, C, BLOCK_C=BLOCK_C)
        return out
