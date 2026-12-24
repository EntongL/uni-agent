import torch
import triton
import triton.language as tl


@triton.jit
def _mean_cos_kernel(X, Out,
                     HW,
                     TOTAL,
                     TILE_SIZE: tl.constexpr,
                     C_CONST: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * TILE_SIZE + tl.arange(0, TILE_SIZE)
    mask = offsets < TOTAL

    b = offsets // HW
    hw = offsets % HW

    # X layout: (B, C, H, W) contiguous => X[b, c, h, w] at b*C*HW + c*HW + hw
    base = b * C_CONST * HW + hw
    total = tl.zeros((TILE_SIZE,), dtype=X.dtype.element_ty)
    for c in tl.static_range(C_CONST):
        vals = tl.load(X + base + c * HW, mask=mask)
        total += vals
    mean_val = total / C_CONST
    res = tl.cos(mean_val)
    # Out layout: (B, 1, H, W) contiguous => Out[b, 0, h, w] at b*HW + hw = offsets
    tl.store(Out + offsets, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_channels, kernel_size, stride, padding):
        super().__init__()
        self.input_channels = input_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

    def forward(self, x):
        B, C, H, W = x.shape
        HW = H * W
        TOTAL = B * HW
        out = torch.empty((B, 1, H, W), device=x.device, dtype=x.dtype)
        TILE_SIZE = 1024
        grid = (triton.cdiv(TOTAL, TILE_SIZE),)
        _mean_cos_kernel[grid](x, out,
                               HW,
                               TOTAL,
                               TILE_SIZE=TILE_SIZE,
                               C_CONST=C)
        return out
