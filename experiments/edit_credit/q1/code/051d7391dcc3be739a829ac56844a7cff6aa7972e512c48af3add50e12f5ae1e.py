import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv2d_softplus_kernel(
    x_ptr,
    w_ptr,
    b_ptr,
    out_ptr,
    N,
    H,
    W,
    in_channels: tl.constexpr,
    out_channels: tl.constexpr,
    kernel_size: tl.constexpr,
    stride: tl.constexpr,
    padding: tl.constexpr,
    dilation: tl.constexpr,
    H_out: tl.constexpr,
    W_out: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_oh = tl.program_id(1)
    pid_ow = tl.program_id(2)

    oh = pid_oh * BLOCK_H + tl.arange(0, BLOCK_H)
    ow = pid_ow * BLOCK_W + tl.arange(0, BLOCK_W)
    oh_mask = oh < H_out
    ow_mask = ow < W_out
    pos_mask = oh_mask[:, None] & ow_mask[None, :]

    ih = oh * stride - padding
    iw = ow * stride - padding

    acc = tl.zeros((BLOCK_H, BLOCK_W), dtype=tl.float32)
    for c in range(0, in_channels):
        for kh in range(0, kernel_size):
            for kw in range(0, kernel_size):
                sh = ih + kh * dilation
                sw = iw + kw * dilation
                valid = pos_mask & (sh >= 0) & (sh < H) & (sw >= 0) & (sw < W)
                x_off = (
                    pid_n * in_channels * H * W
                    + c * H * W
                    + sh[:, None] * W
                    + sw[None, :]
                )
                x = tl.load(
                    x_ptr + x_off,
                    mask=valid,
                    other=0.0,
                ).to(tl.float32)
                w_off = c * kernel_size * kernel_size + kh * kernel_size + kw
                wt = tl.load(w_ptr + w_off).to(tl.float32)
                acc += x * wt

    for oc in range(0, out_channels):
        bias = tl.load(b_ptr + oc).to(tl.float32)
        v = acc + bias
        sp = tl.math.log1p(tl.exp(-tl.abs(v))) + tl.maximum(v, 0.0)
        out_off = (
            pid_n * out_channels * H_out * W_out
            + oc * H_out * W_out
            + oh[:, None] * W_out
            + ow[None, :]
        )
        tl.store(out_ptr + out_off, sp.to(out_ptr.dtype.element_ty), mask=pos_mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, dilation):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        weight = torch.empty(
            out_channels, in_channels, kernel_size, kernel_size, dtype=torch.float32
        )
        nn.init.kaiming_uniform_(weight, a=5 ** 0.5)
        fan_in = in_channels * kernel_size * kernel_size
        bound = (1.0 / fan_in) ** 0.5
        bias = torch.empty(out_channels, dtype=torch.float32)
        nn.init.uniform_(bias, -bound, bound)
        self.register_buffer("weight", weight)
        self.register_buffer("bias", bias)

    def forward(self, x):
        device = x.device
        dtype = x.dtype
        N, C, H, W = x.shape
        k = self.kernel_size
        s = self.stride
        p = self.padding
        d = self.dilation
        H_out = (H + 2 * p - d * (k - 1) - 1) // s + 1
        W_out = (W + 2 * p - d * (k - 1) - 1) // s + 1
        out = torch.empty(
            N, self.out_channels, H_out, W_out, device=device, dtype=dtype
        )
        w = self.weight
        b = self.bias
        if w.device != device:
            w = w.to(device)
            b = b.to(device)
        x = x.contiguous()
        BLOCK_H = 8
        BLOCK_W = 8
        grid = (
            N,
            triton.cdiv(H_out, BLOCK_H),
            triton.cdiv(W_out, BLOCK_W),
        )
        _conv2d_softplus_kernel[grid](
            x,
            w,
            b,
            out,
            N,
            H,
            W,
            in_channels=C,
            out_channels=self.out_channels,
            kernel_size=k,
            stride=s,
            padding=p,
            dilation=d,
            H_out=H_out,
            W_out=W_out,
            BLOCK_H=BLOCK_H,
            BLOCK_W=BLOCK_W,
        )
        return out
