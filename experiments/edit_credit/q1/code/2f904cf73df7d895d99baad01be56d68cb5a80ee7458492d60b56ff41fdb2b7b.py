import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_sum_kernel(x_ptr, bias_ptr, out_ptr,
                     HW,
                     BLOCK_F: tl.constexpr,
                     BLOCK_HW: tl.constexpr):
    b = tl.program_id(0)

    f_off = tl.arange(0, BLOCK_F)
    hw_off = tl.arange(0, BLOCK_HW)

    # x is contiguous (B, F, HW): batch stride = F*HW, feature stride = HW.
    # Loop over HW in chunks so the tile (BLOCK_F * BLOCK_HW) stays small
    # enough for the NPU unified buffer.
    base = x_ptr + b * HW * BLOCK_F
    acc = tl.zeros((BLOCK_HW,), dtype=x_ptr.dtype.element_ty)
    for start in range(0, HW, BLOCK_HW):
        ptrs = base + f_off[:, None] * HW + (start + hw_off)[None, :]
        x = tl.load(ptrs)
        acc += tl.sum(tl.math.tanh(x), axis=0)

    bias_val = tl.load(bias_ptr)
    out_ptrs = out_ptr + b * HW + hw_off
    tl.store(out_ptrs, acc + bias_val)


class ModelNew(nn.Module):
    def __init__(self, in_features, bias_shape):
        super().__init__()
        self.tanh = nn.Tanh()
        self.in_features = in_features
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        B, F, H, W = x.shape
        x = x.contiguous()
        HW = H * W
        out = torch.empty((B, 1, H, W), device=x.device, dtype=x.dtype)

        grid = (B,)
        _tanh_sum_kernel[grid](x, self.bias, out, HW,
                               BLOCK_F=F, BLOCK_HW=128)
        return out
