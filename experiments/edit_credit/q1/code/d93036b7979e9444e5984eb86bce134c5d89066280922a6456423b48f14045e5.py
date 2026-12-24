import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _unfold_min_kernel(
    x_ptr, out_ptr,
    N, C, H, W,
    kH, kW,
    stride_h, stride_w,
    pad_h, pad_w,
    dilation_h, dilation_w,
    out_h, out_w,
    total,
):
    # out has shape [N, C*kH*kW]; element (n, ci) with ci = c*kH*kW + kh*kW + kw
    # is the min over all window positions (oy, ox) of x[n, c, ih, iw]
    # where ih = oy*stride_h - pad_h + kh*dilation_h
    #        iw = ox*stride_w - pad_w + kw*dilation_w
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)

    for t in range(pid, total, num_progs):
        ci = t % (C * kH * kW)
        n = t // (C * kH * kW)
        c = ci // (kH * kW)
        rem = ci % (kH * kW)
        kh = rem // kW
        kw = rem % kW

        acc = float('inf')
        for oy in range(out_h):
            ih = oy * stride_h - pad_h + kh * dilation_h
            ih_ok = (ih >= 0) & (ih < H)
            if ih_ok:
                for ox in range(out_w):
                    iw = ox * stride_w - pad_w + kw * dilation_w
                    iw_ok = (iw >= 0) & (iw < W)
                    if iw_ok:
                        idx = ((n * C + c) * H + ih) * W + iw
                        val = tl.load(x_ptr + idx)
                        if val < acc:
                            acc = val

        tl.store(out_ptr + t, acc)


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
        out = torch.empty((N, C * self.kH * self.kW), dtype=x.dtype, device=x.device)
        total = N * C * self.kH * self.kW
        grid = (256,)
        _unfold_min_kernel[grid](
            x, out,
            N, C, H, W,
            self.kH, self.kW,
            self.stride_h, self.stride_w,
            self.pad_h, self.pad_w,
            self.dilation_h, self.dilation_w,
            out_h, out_w,
            total,
        )
        return out
