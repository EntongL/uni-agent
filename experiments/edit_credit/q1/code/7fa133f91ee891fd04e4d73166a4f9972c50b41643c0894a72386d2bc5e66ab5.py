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
    total,
):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)

    for t in range(pid, total, num_progs):
        ox = t % out_w
        rem = t // out_w
        oy = rem % out_h
        n = rem // out_h

        ih0 = oy * stride_h - pad_h
        iw0 = ox * stride_w - pad_w

        acc = float('inf')
        for kh in range(kH):
            for kw in range(kW):
                ih = ih0 + kh * dilation_h
                iw = iw0 + kw * dilation_w
                in_bounds = (ih >= 0) & (ih < H) & (iw >= 0) & (iw < W)
                for c in range(C):
                    idx = ((n * C + c) * H + ih) * W + iw
                    val = tl.load(x_ptr + idx, mask=in_bounds, other=float('inf'))
                    if val < acc:
                        acc = val

        out_idx = t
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
        total = N * out_h * out_w
        grid = (256,)
        _min_pool_kernel[grid](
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
