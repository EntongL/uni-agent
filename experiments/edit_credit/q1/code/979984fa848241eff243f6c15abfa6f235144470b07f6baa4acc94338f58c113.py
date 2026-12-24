import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_sum_kernel(X, BIAS, OUT,
                     in_features, hw,
                     BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr):
    b = tl.program_id(0)
    tile = tl.program_id(1)

    x_base = X + b * in_features * hw

    acc = tl.zeros((BLOCK_H, BLOCK_W), dtype=X.dtype.element_ty)
    for f in range(in_features):
        offs_h = tile * BLOCK_H + tl.arange(0, BLOCK_H)
        offs_w = tl.arange(0, BLOCK_W)
        mask = (offs_h < hw) & (offs_w < hw)
        ptrs = x_base + f * hw + offs_h[:, None] * hw + offs_w[None, :]
        v = tl.load(ptrs, mask=mask, other=0.0)
        acc += tl.math.tanh(v)

    # bias is shape (1,1) -> scalar broadcast
    bval = tl.load(BIAS)

    offs_h = tile * BLOCK_H + tl.arange(0, BLOCK_H)
    offs_w = tl.arange(0, BLOCK_W)
    mask = (offs_h < hw) & (offs_w < hw)
    out_ptr = OUT + b * hw + offs_h[:, None] * hw + offs_w[None, :]
    tl.store(out_ptr, acc + bval, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, bias_shape):
        super().__init__()
        self.in_features = in_features
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        B, F, H, W = x.shape
        hw = H * W
        x2d = x.view(B, F, hw)
        out = torch.empty((B, 1, H, W), dtype=x.dtype, device=x.device)
        out2d = out.view(B, hw)

        BLOCK_H = 32
        BLOCK_W = 32
        # pad hw up to multiple of BLOCK_H for tiling
        tiles = (hw + BLOCK_H - 1) // BLOCK_H
        grid = (B, tiles)
        _tanh_sum_kernel[grid](x2d, self.bias, out2d, F, hw,
                               BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W)
        return out
