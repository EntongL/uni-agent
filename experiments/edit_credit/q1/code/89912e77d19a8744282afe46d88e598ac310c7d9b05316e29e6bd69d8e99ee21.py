import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sum_maxpool3d_kernel(
    x_ptr, out_ptr,
    in_channels,
    H, W, D,
    kh, kw, kd,
    sh, sw, sd,
    out_h, out_w, out_d,
):
    oh = tl.program_id(0)
    ow = tl.program_id(1)
    od = tl.program_id(2)

    # PyTorch 5D contiguous strides: (C, D, H, W) -> offset = c*H*W*D + d*H*W + h*W + w
    hwd = H * W * D
    hw = H * W
    max_val = tl.full((1,), float('-inf'), dtype=x_ptr.dtype.element_ty)
    for hh in range(0, kh):
        for ww in range(0, kw):
            for dd in range(0, kd):
                h = oh * sh + hh
                w = ow * sw + ww
                d = od * sd + dd
                s = tl.zeros((1,), dtype=x_ptr.dtype.element_ty)
                for c in range(0, in_channels):
                    val = tl.load(x_ptr + c * hwd + d * hw + h * W + w)
                    s += val
                max_val = tl.maximum(max_val, s)
    tl.store(out_ptr + oh * out_w * out_d + ow * out_d + od, tl.max(max_val))


class ModelNew(nn.Module):
    def __init__(self, in_channels, kernel_size, pooling_ratio):
        super().__init__()
        self.in_channels = in_channels
        self.kh, self.kw, self.kd = kernel_size
        self.sh, self.sw, self.sd = pooling_ratio

    def forward(self, x):
        x = x.contiguous()
        _, C, H, W, D = x.shape
        oh = H // self.sh
        ow = W // self.sw
        od = D // self.sd
        out = torch.empty((1, 1, oh, ow, od), dtype=x.dtype, device=x.device)
        grid = (oh, ow, od)
        _sum_maxpool3d_kernel[grid](
            x, out,
            C, H, W, D,
            self.kh, self.kw, self.kd,
            self.sh, self.sw, self.sd,
            oh, ow, od,
        )
        return out
