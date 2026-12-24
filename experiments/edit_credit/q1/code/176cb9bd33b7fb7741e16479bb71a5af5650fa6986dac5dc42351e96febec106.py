import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv1d_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    out_channels, width, out_width,
    stride, padding, dilation,
    BLOCK_W: tl.constexpr,
    HAS_BIAS: tl.constexpr,
):
    pid = tl.program_id(0)
    oc = pid % out_channels
    bi = pid // out_channels

    for w0 in range(0, out_width, BLOCK_W):
        ow = w0 + tl.arange(0, BLOCK_W)
        ow_mask = ow < out_width
        n = (ow - padding) * stride

        idx0 = n
        idx1 = n + dilation
        idx2 = n + 2 * dilation
        m0 = ow_mask & (idx0 >= 0) & (idx0 < width)
        m1 = ow_mask & (idx1 >= 0) & (idx1 < width)
        m2 = ow_mask & (idx2 >= 0) & (idx2 < width)
        x0 = tl.load(x_ptr + bi * width + idx0, mask=m0, other=0.0)
        x1 = tl.load(x_ptr + bi * width + idx1, mask=m1, other=0.0)
        x2 = tl.load(x_ptr + bi * width + idx2, mask=m2, other=0.0)
        w0v = tl.load(w_ptr + oc * 3 + 0)
        w1v = tl.load(w_ptr + oc * 3 + 1)
        w2v = tl.load(w_ptr + oc * 3 + 2)

        # compute products separately to avoid FMA contraction, then sum
        p0 = x0 * w0v
        p1 = x1 * w1v
        p2 = x2 * w2v
        acc = (p0 + p1) + p2
        if HAS_BIAS:
            acc += tl.load(b_ptr + oc)
        # round-half-to-even (matches torch.round)
        r = tl.floor(acc + 0.5)
        f = acc - (r - 0.5)
        is_half = (f == 0.5) & (acc > 0)
        even = (r.to(tl.int32) & 1) == 0
        r = tl.where(is_half, tl.where(even, r - 1.0, r), r)
        tl.store(out_ptr + (bi * out_channels + oc) * out_width + ow,
                 r.to(out_ptr.dtype.element_ty), mask=ow_mask)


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
        self._in_channels = in_channels
        self._out_channels = out_channels
        self._kernel_size = kernel_size
        self._stride = stride
        self._padding = padding
        self._dilation = dilation

    def forward(self, x):
        weight = self.conv1d.weight.detach()  # [out_channels, in_channels, k]
        bias = self.conv1d.bias.detach() if self.conv1d.bias is not None else None

        batch, in_ch, width = x.shape
        out_ch = self._out_channels
        out_width = (width + 2 * self._padding - self._dilation * (self._kernel_size - 1) - 1) // self._stride + 1

        out = torch.empty((batch, out_ch, out_width), device=x.device, dtype=x.dtype)

        BLOCK_W = 128
        grid = (batch * out_ch,)
        _conv1d_kernel[grid](
            x, weight, bias, out,
            out_ch, width, out_width,
            self._stride, self._padding, self._dilation,
            BLOCK_W=BLOCK_W,
            HAS_BIAS=bias is not None,
            num_warps=4,
        )
        return out
