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

    ics_per_group = in_ch // groups
    ocs_per_group = out_ch // groups
    group = oc // ocs_per_group
    ic_start = group * ics_per_group

    wbase = oc * ksize * ics_per_group

    for w0 in range(0, width, BLOCK_W):
        widx = w0 + tl.arange(0, BLOCK_W)
        mask_w = widx < width
        acc = tl.zeros((BLOCK_W,), dtype=tl.float32)
        for k in range(ksize):
            for ic in range(ics_per_group):
                xidx = (widx + k * dilation) - padding
                xmask = mask_w & (xidx >= 0) & (xidx < width)
                xv = tl.load(
                    x_ptr + b * in_ch * width + (ic_start + ic) * width + xidx,
                    mask=xmask, other=0.0,
                ).to(tl.float32)
                wv = tl.load(w_ptr + wbase + k * ics_per_group + ic)
                acc += xv * wv
        if has_bias:
            acc += tl.load(b_ptr + oc)
        # emulate torch.round (banker's rounding, halves to even)
        r = tl.floor(acc)
        frac = acc - r
        r_even = (r.to(tl.int32) % 2) == 0
        outv = tl.where(
            frac > 0.5, r + 1.0,
            tl.where(frac < 0.5, r, tl.where(r_even, r, r + 1.0)),
        )
        tl.store(
            out_ptr + b * out_ch * width + oc * width + widx,
            outv.to(out_ptr.dtype.element_ty),
            mask=mask_w,
        )


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, dilation, groups, bias):
        super().__init__()
        self.conv1d = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            groups=groups,
            bias=bias,
        )
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.groups = groups
        self.has_bias = bias

    def forward(self, x):
        out = torch.empty((x.shape[0], self.conv1d.out_channels, x.shape[2]),
                          device=x.device, dtype=x.dtype)
        grid = (x.shape[0], self.conv1d.out_channels)
        _conv1d_kernel[grid](
            x, self.conv1d.weight, self.conv1d.bias, out,
            x.shape[0], self.conv1d.in_channels, self.conv1d.out_channels, x.shape[2],
            self.conv1d.kernel_size[0], self.stride, self.padding, self.dilation, self.groups,
            self.has_bias,
            BLOCK_W=64,
        )
        return out
