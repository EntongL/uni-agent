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
    BLOCK: tl.constexpr,
):
    # Each program handles one output spatial position (oh, ow, od)
    oh = tl.program_id(0)
    ow = tl.program_id(1)
    od = tl.program_id(2)

    # Sum over channels: x has shape (1, C, H, W, D)
    # base offset for channel c at (h, w, d): c * H * W * D + h * W * D + w * D + d
    hw = H * W
    acc = tl.zeros((BLOCK,), dtype=x_ptr.dtype.element_ty)
    for c in range(0, in_channels):
        # gather the 3x3x3 window for this output position
        # window h in [oh*sh, oh*sh+kh), etc.
        # We'll compute max over the window of the summed tensor.
        # First compute summed value at each window point.
        pass

    # Compute summed tensor value at each window point, then max.
    # window size kh*kw*kd
    max_val = tl.full((1,), float('-inf'), dtype=x_ptr.dtype.element_ty)
    for hh in range(0, kh):
        for ww in range(0, kw):
            for dd in range(0, kd):
                h = oh * sh + hh
                w = ow * sw + ww
                d = od * sd + dd
                # sum over channels at (h, w, d)
                s = tl.zeros((1,), dtype=x_ptr.dtype.element_ty)
                for c in range(0, in_channels):
                    val = tl.load(x_ptr + c * hw * D + h * D + w * D + d)
                    s += val
                max_val = tl.maximum(max_val, s)
    tl.store(out_ptr + oh * (W // sw) * (D // sd) + ow * (D // sd) + od, max_val)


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
            BLOCK=1,
        )
        return out
