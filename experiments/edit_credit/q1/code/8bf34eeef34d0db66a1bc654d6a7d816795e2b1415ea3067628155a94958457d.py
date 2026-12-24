import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv_transpose_kernel(
    X, W, B, OUT,
    C_in, C_out, H_in, W_in, H_out, W_out,
    K, S, P,
    BM: tl.constexpr, BN: tl.constexpr,
):
    pid = tl.program_id(0)
    h_out = tl.program_id(1)
    w_out = tl.program_id(2)

    oc = pid // BM
    oc_rem = pid - oc * BM

    out_ptrs = OUT + (oc * BM + oc_rem)[:, None] * (H_out * W_out) \
        + (h_out * BN + tl.arange(0, BN))[None, :] * W_out + w_out
    mask = (h_out * BN + tl.arange(0, BN))[None, :] < H_out

    acc = tl.zeros((BM, BN), dtype=tl.float32)

    for ic in range(C_in):
        for ky in range(K):
            for kx in range(K):
                ioy = h_out * S + ky - P
                iox = w_out * S + kx - P
                in_mask = (ioy >= 0) & (ioy < H_in) & (iox >= 0) & (iox < W_in)
                x_ptrs = X + (ic * H_in + ioy) * W_in + iox
                x = tl.load(x_ptrs, mask=in_mask, other=0.0)
                w_ptrs = W + (oc * BM + oc_rem) * (C_in * K * K) \
                    + ic * (K * K) + ky * K + kx
                w = tl.load(w_ptrs)
                acc += x[None, :] * w[:, None]

    bias_ptrs = B + oc * BM + oc_rem
    bias = tl.load(bias_ptrs)
    acc += bias[:, None]

    tl.store(out_ptrs, acc, mask=mask)


@triton.jit
def _relu_maxpool_kernel(
    IN, OUT,
    C, H, W,  # input spatial (after deconv)
    BM: tl.constexpr, BN: tl.constexpr,
):
    pid = tl.program_id(0)
    oh = tl.program_id(1)
    ow = tl.program_id(2)

    oc = pid // BM
    oc_rem = pid - oc * BM

    iy = oh * 2 + tl.arange(0, 2)
    ix = ow * 2 + tl.arange(0, 2)

    in_ptrs = IN + (oc * BM + oc_rem)[:, None, None] * (H * W) \
        + iy[None, :, None] * W + ix[None, None, :]
    mask = (iy[None, :, None] < H) & (ix[None, None, :] < W)
    x = tl.load(in_ptrs, mask=mask, other=0.0)
    x = tl.maximum(x, 0.0)
    m = tl.max(x, axis=(1, 2))

    out_ptrs = OUT + (oc * BM + oc_rem) * ((H // 2) * (W // 2)) + oh * (W // 2) + ow
    tl.store(out_ptrs, m)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding,
                 output_padding, bias):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.output_padding = output_padding
        self.bias = bias
        self.deconv = nn.ConvTranspose2d(
            in_channels, out_channels, kernel_size,
            stride=stride, padding=padding, output_padding=output_padding, bias=bias,
        )

    def forward(self, x):
        B, C_in, H_in, W_in = x.shape
        C_out = self.out_channels
        K = self.kernel_size
        S = self.stride
        P = self.padding
        H_out = (H_in - 1) * S - 2 * P + K + self.output_padding
        W_out = (W_in - 1) * S - 2 * P + K + self.output_padding

        out = torch.empty((B, C_out, H_out, W_out), device=x.device, dtype=x.dtype)
        w = self.deconv.weight
        bias_buf = self.deconv.bias

        BN = 16
        grid = (C_out, H_out, W_out)
        _conv_transpose_kernel[grid](
            x, w, bias_buf, out,
            C_in, C_out, H_in, W_in, H_out, W_out,
            K, S, P,
            BM=16, BN=BN,
        )

        ph = H_out // 2
        pw = W_out // 2
        pooled = torch.empty((B, C_out, ph, pw), device=x.device, dtype=x.dtype)
        BM = 16
        grid2 = (C_out, ph, pw)
        _relu_maxpool_kernel[grid2](
            out, pooled, C_out, H_out, W_out,
            BM=BM, BN=16,
        )
        return pooled
