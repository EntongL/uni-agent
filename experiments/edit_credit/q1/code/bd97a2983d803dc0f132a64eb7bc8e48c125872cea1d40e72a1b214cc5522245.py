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
):
    # Grid: 1-D over all output pixels (batch * out_ch * OUT_H * OUT_W).
    # Each program computes one output pixel using scalar-indexed 2-D loads
    # (robust on NPU, no 2-D gather tiles). Grid dim <= 65535.
    #
    # The conv is accumulated in fp32 to match the reference's full-precision
    # Conv2d, then softplus is applied in fp32 and the result is stored in the
    # output (fp16) dtype.
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)

    total = batch_size * out_ch * OUT_H * OUT_W

    for base in range(pid, total, nprog):
        ow = base % OUT_W
        t = base // OUT_W
        oh = t % OUT_H
        no = t // OUT_H
        oc = no % out_ch
        n = no // out_ch

        acc = tl.zeros((), dtype=tl.float32)
        for ic in range(0, in_ch):
            for kh in range(0, ksize):
                for kw in range(0, ksize):
                    xh = oh * stride - padding + kh * dilation
                    xw = ow * stride - padding + kw * dilation
                    valid = (xh >= 0) & (xh < H) & (xw >= 0) & (xw < W)
                    x_off = n * in_ch * H * W + ic * H * W + xh * W + xw
                    xv = tl.load(x_ptr + x_off, mask=valid, other=0.0).to(tl.float32)
                    w_off = oc * in_ch * ksize * ksize + ic * ksize * ksize + kh * ksize + kw
                    wv = tl.load(w_ptr + w_off).to(tl.float32)
                    acc += xv * wv

        b_val = tl.load(b_ptr + oc).to(tl.float32)
        acc += b_val
        acc = tl.log(1.0 + tl.exp(acc))

        out_off = n * out_ch * OUT_H * OUT_W + oc * OUT_H * OUT_W + oh * OUT_W + ow
        tl.store(out_ptr + out_off, acc.to(out_ptr.dtype.element_ty))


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

        # Store in the input dtype (fp16 on the NPU), matching the golden dtype.
        out = torch.empty((n, out_ch, OUT_H, OUT_W), dtype=x.dtype, device=x.device)

        grid = (256,)

        _conv2d_softplus_kernel[grid](
            x, weight, bias, out,
            n, c, out_ch, H, W,
            ksize, stride, padding, dilation,
            OUT_H, OUT_W,
        )
        return out
