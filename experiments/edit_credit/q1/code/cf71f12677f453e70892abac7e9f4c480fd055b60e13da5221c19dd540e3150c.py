import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv1d_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    batch, in_ch, out_ch, width,
    ksize, stride, padding, dilation, groups,
    has_bias,
    BLOCK_W: tl.constexpr,
):
    b = tl.program_id(0)
    oc = tl.program_id(1)

    # input channel group for this output channel
    ics_per_group = in_ch // groups
    ocs_per_group = out_ch // groups
    group = oc // ocs_per_group
    ic_start = group * ics_per_group

    wbase = oc * ksize * ics_per_group

    woff = tl.arange(0, ksize)
    icoff = tl.arange(0, ics_per_group)

    for w0 in range(0, width, BLOCK_W):
        widx = w0 + tl.arange(0, BLOCK_W)
        mask_w = widx < width
        acc = tl.zeros((BLOCK_W,), dtype=tl.float32)
        for k in range(ksize):
            xidx = (w0 + k * dilation) - padding
            xmask = mask_w & (xidx >= 0) & (xidx < width)
            for ic in range(ics_per_group):
                xv = tl.load(
                    x_ptr + b * in_ch * width + (ic_start + ic) * width + xidx,
                    mask=xmask, other=0.0,
                ).to(tl.float32)
                wv = tl.load(w_ptr + wbase + k * ics_per_group + ic)
                acc += xv * wv
        if has_bias:
            acc += tl.load(b_ptr + oc)
        acc = tl.round(acc)
        tl.store(
            out_ptr + b * out_ch * width + oc * width + widx,
            acc.to(out_ptr.dtype.element_ty),
            mask=mask_w,
        )


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, dilation, groups, bias):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.groups = groups
        self.bias = bias
        self.weight = nn.Parameter(torch.empty(out_channels, in_channels // groups, kernel_size))
        self.bias_param = nn.Parameter(torch.empty(out_channels)) if bias else None

    def forward(self, x):
        out = torch.empty((x.shape[0], self.out_channels, x.shape[2]),
                          device=x.device, dtype=x.dtype)
        grid = (x.shape[0], self.out_channels)
        _conv1d_kernel[grid](
            x, self.weight, self.bias_param, out,
            x.shape[0], self.in_channels, self.out_channels, x.shape[2],
            self.kernel_size, self.stride, self.padding, self.dilation, self.groups,
            self.bias is not None,
            BLOCK_W=64,
        )
        return out
