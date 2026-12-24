import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ct2d_deconv_kernel(
    X, W, BIAS, Y,
    B, C_in, H_in, W_in, C_out, H_out, W_out,
    K, S, P, OP,
    HAS_BIAS: tl.constexpr,
    BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr,
):
    pid_h = tl.program_id(0)
    pid_w = tl.program_id(1)
    pid_co = tl.program_id(2)
    pid_n = tl.program_id(3)

    oh0 = pid_h * BLOCK_H
    ow0 = pid_w * BLOCK_W
    offs_h = tl.arange(0, BLOCK_H)
    offs_w = tl.arange(0, BLOCK_W)
    oh0b = oh0 + offs_h[:, None]          # (BH,1)
    ow0b = ow0 + offs_w[None, :]          # (1,BW)
    rmask = (offs_h < H_out - oh0)[:, None] & (offs_w < W_out - ow0)[None, :]

    acc = tl.zeros((BLOCK_H, BLOCK_W), dtype=Y.dtype.element_ty)

    for ic in tl.range(0, C_in):
        base = ((pid_n * C_in + ic) * H_in) * W_in
        for kh in tl.range(0, K):
            for kw in tl.range(0, K):
                # w_val: W[co, ic, kh, kw]
                w_val = tl.load(W + ((pid_co * C_in + ic) * K + kh) * K + kw)
                # exact source integer coords for each (oh,ow) in block
                ih = (oh0b - P - kh) // S        # (BH,1)
                iw = (ow0b - P - kw) // S        # (1,BW)
                src_mask = (ih >= 0) & (ih < H_in) & (iw >= 0) & (iw < W_in) & rmask
                xv = tl.load(X + base + ih * W_in + iw, mask=src_mask, other=0.0)
                acc += xv * w_val

    if HAS_BIAS:
        acc += tl.load(BIAS + pid_co)

    tl.store(Y + ((pid_n * C_out + pid_co) * H_out + oh0b) * W_out + ow0b, acc, mask=rmask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose2d(
            in_channels, out_channels, kernel_size, stride=stride, padding=padding,
            output_padding=output_padding,
        )
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.output_padding = output_padding

    def forward(self, x):
        x = torch.acos(x)
        B, C_in, H_in, W_in = x.shape
        C_out = self.out_channels
        K = self.kernel_size
        S = self.stride
        P = self.padding
        OP = self.output_padding
        H_out = (H_in - 1) * S - 2 * P + K + OP
        W_out = (W_in - 1) * S - 2 * P + K + OP
        dev = x.device
        y = torch.empty((B, C_out, H_out, W_out), device=dev, dtype=x.dtype)
        W = self.conv_transpose.weight
        bias = self.conv_transpose.bias
        BLOCK_H = 8
        BLOCK_W = 8
        grid = (
            triton.cdiv(H_out, BLOCK_H),
            triton.cdiv(W_out, BLOCK_W),
            C_out,
            B,
        )
        _ct2d_deconv_kernel[grid](
            x, W, bias if bias is not None else W, y,
            B, C_in, H_in, W_in, C_out, H_out, W_out,
            K, S, P, OP,
            HAS_BIAS=bias is not None,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
        )
        return y
