import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv2d_softplus_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    batch_size, in_ch, out_ch, H, W,
    ksize, stride, padding, dilation,
    OUT_H, OUT_W,
    BLOCK_W: tl.constexpr,
):
    # Grid: 1-D over (batch * out_ch * OUT_H). Each program computes one
    # output row (n, oc, oh) and loops over its width tiles. Grid dim <= 65535.
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)

    total = batch_size * out_ch * OUT_H

    for base in range(pid, total, nprog):
        oh = base % OUT_H
        no = base // OUT_H
        oc = no % out_ch
        n = no // out_ch

        # Base input row index (no -padding shift); W is contiguous.
        row_base = n * in_ch * H * W + (oh * stride - padding) * W

        # Loop over output width tiles.
        for ow0 in range(0, OUT_W, BLOCK_W):
            ow = ow0 + tl.arange(0, BLOCK_W)
            ow_mask = ow < OUT_W

            acc = tl.zeros((BLOCK_W,), dtype=tl.float32)
            for ic in range(0, in_ch):
                for kh in range(0, ksize):
                    for kw in range(0, ksize):
                        xw = ow - padding + kw * dilation
                        valid = (xw >= 0) & (xw < W) & ow_mask
                        wv = tl.load(w_ptr + oc * in_ch * ksize * ksize + ic * ksize * ksize + kh * ksize + kw)
                        if kh == 0:
                            xv = tl.load(x_ptr + row_base - W + xw, mask=valid, other=0.0)
                        elif kh == 1:
                            xv = tl.load(x_ptr + row_base + xw, mask=valid, other=0.0)
                        else:
                            xv = tl.load(x_ptr + row_base + W + xw, mask=valid, other=0.0)
                        acc += xv * wv

            b_val = tl.load(b_ptr + oc)
            acc += b_val
            acc = tl.log(1.0 + tl.exp(acc))

            out_off = (
                n * out_ch * OUT_H * OUT_W
                + oc * OUT_H * OUT_W
                + oh * OUT_W
                + ow
            )
            tl.store(out_ptr + out_off, acc, mask=ow_mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, dilation):
        super().__init__()
        self.conv2d = nn.Conv2d(
            in_channels, out_channels, kernel_size,
            stride=stride, padding=padding, dilation=dilation,
        )

    def forward(self, x):
        weight = self.conv2d.weight  # [out_ch, in_ch, k, k]
        bias = self.conv2d.bias      # [out_ch]

        n, c, H, W = x.shape
        out_ch = weight.shape[0]
        ksize = weight.shape[2]
        stride = self.conv2d.stride[0]
        padding = self.conv2d.padding[0]
        dilation = self.conv2d.dilation[0]

        OUT_H = (H + 2 * padding - dilation * (ksize - 1) - 1) // stride + 1
        OUT_W = (W + 2 * padding - dilation * (ksize - 1) - 1) // stride + 1

        out = torch.empty((n, out_ch, OUT_H, OUT_W), dtype=x.dtype, device=x.device)

        BLOCK_W = 32
        grid = (256,)

        _conv2d_softplus_kernel[grid](
            x, weight, bias, out,
            n, c, out_ch, H, W,
            ksize, stride, padding, dilation,
            OUT_H, OUT_W,
            BLOCK_W=BLOCK_W,
        )
        return out
