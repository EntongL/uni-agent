import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _min_pool_kernel(
    x_ptr, out_ptr,
    N, C, H, W,
    kH, kW,
    stride_h, stride_w,
    pad_h, pad_w,
    dilation_h, dilation_w,
    out_h, out_w,
    BLOCK: tl.constexpr,
):
    n = tl.program_id(0)
    oy = tl.program_id(1)
    ox = tl.program_id(2)

    # input top-left of the (dilated) receptive field
    ih0 = oy * stride_h - pad_h
    iw0 = ox * stride_w - pad_w

    acc = tl.full([1], float('inf'), dtype=tl.float32)

    for kh in range(kH):
        for kw in range(kW):
            ih = ih0 + kh * dilation_h
            iw = iw0 + kw * dilation_w
            # gather over channels
            for c in range(C):
                in_bounds = (ih >= 0) & (ih < H) & (iw >= 0) & (iw < W)
                # index into x[n, c, ih, iw]
                idx = ((n * C + c) * H + ih) * W + iw
                val = tl.load(x_ptr + idx, mask=in_bounds, other=float('inf'))
                acc = tl.minimum(acc, val)

    out_idx = (n * out_h + oy) * out_w + ox
    tl.store(out_ptr + out_idx, acc)


class ModelNew(nn.Module):
    def __init__(self, kernel_size, stride, padding, dilation):
        super().__init__()
        if isinstance(kernel_size, (tuple, list)):
            self.kH, self.kW = int(kernel_size[0]), int(kernel_size[1])
        else:
            self.kH = self.kW = int(kernel_size)
        if isinstance(stride, (tuple, list)):
            self.stride_h, self.stride_w = int(stride[0]), int(stride[1])
        else:
            self.stride_h = self.stride_w = int(stride)
        if isinstance(padding, (tuple, list)):
            self.pad_h, self.pad_w = int(padding[0]), int(padding[1])
        else:
            self.pad_h = self.pad_w = int(padding)
        if isinstance(dilation, (tuple, list)):
            self.dilation_h, self.dilation_w = int(dilation[0]), int(dilation[1])
        else:
            self.dilation_h = self.dilation_w = int(dilation)

    def forward(self, x):
        N, C, H, W = x.shape
        out_h = (H + 2 * self.pad_h - self.dilation_h * (self.kH - 1) - 1) // self.stride_h + 1
        out_w = (W + 2 * self.pad_w - self.dilation_w * (self.kW - 1) - 1) // self.stride_w + 1
        out = torch.empty((N, out_h, out_w), dtype=x.dtype, device=x.device)
        grid = (N, out_h, out_w)
        _min_pool_kernel[grid](
            x, out,
            N, C, H, W,
            self.kH, self.kW,
            self.stride_h, self.stride_w,
            self.pad_h, self.pad_w,
            self.dilation_h, self.dilation_w,
            out_h, out_w,
            BLOCK=1,
        )
        return out
