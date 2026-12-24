import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv_transpose_kernel(
    X, W, B, OUT,
    Bc, C_in, C_out, H_in, W_in, H_out, W_out,
    K, S, P,
    BM: tl.constexpr, BN: tl.constexpr,
):
    # 3D grid: (oc_blocks, h_out, w_out). Each program loops over batch.
    pid = tl.program_id(0)
    h_out = tl.program_id(1)
    w_out = tl.program_id(2)

    oc = pid // BM
    oc_rem = pid - oc * BM
    oc_idx = oc * BM + oc_rem  # [BM]

    h_off = h_out * BN + tl.arange(0, BN)  # [BN]
    h_mask = h_off < H_out

    for b in range(Bc):
        # X[b, ic, ioy, iox]
        x_base = X + b * (C_in * H_in * W_in)
        w_base = W + oc_idx[:, None] * (C_in * K * K)  # [BM,1]

        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for ic in range(C_in):
            for ky in range(K):
                for kx in range(K):
                    ioy = h_out * S + ky - P
                    iox = w_out * S + kx - P
                    in_mask = (ioy >= 0) & (ioy < H_in) & (iox >= 0) & (iox < W_in)
                    # x[BN] over h_off
                    x_ptrs = x_base + ic * (H_in * W_in) + ioy * W_in + iox
                    x = tl.load(x_ptrs + h_off, mask=in_mask & h_mask, other=0.0)
                    # w[BM] over oc_idx
                    w_ptrs = w_base + ic * (K * K) + ky * K + kx
                    w = tl.load(w_ptrs)
                    acc += x[None, :] * w[:, None]

        bias = tl.load(B + oc_idx)
        acc += bias[:, None]

        # OUT[b, oc, h_off, w_out]
        out_ptrs = OUT + b * (C_out * H_out * W_out) + oc_idx[:, None] * (H_out * W_out) \
            + h_off[None, :] * W_out + w_out
        tl.store(out_ptrs, acc, mask=h_mask[None, :])


@triton.jit
def _relu_maxpool_kernel(
    IN, OUT,
    Bc, C, H, W, Hh, Ww,
    BM: tl.constexpr, BN: tl.constexpr,
):
    # 3D grid: (oc_blocks, oh, ow). Each program loops over batch.
    pid = tl.program_id(0)
    oh = tl.program_id(1)
    ow = tl.program_id(2)

    oc = pid // BM
    oc_rem = pid - oc * BM
    oc_idx = oc * BM + oc_rem  # [BM]

    iy = oh * 2 + tl.arange(0, 2)
    ix = ow * 2 + tl.arange(0, 2)

    for b in range(Bc):
        in_base = IN + b * (C * H * W)
        # in[BM,2,2]
        in_ptrs = in_base + oc_idx[:, None, None] * (H * W) \
            + iy[None, :, None] * W + ix[None, None, :]
        mask = (iy[None, :, None] < H) & (ix[None, None, :] < W)
        x = tl.load(in_ptrs, mask=mask, other=0.0)
        x = tl.maximum(x, 0.0)
        m = tl.max(x, axis=(1, 2))  # [BM]

        out_ptrs = OUT + b * (C * Hh * Ww) + oc_idx * (Hh * Ww) + oh * Ww + ow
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
        Bc, C_in, H_in, W_in = x.shape
        C_out = self.out_channels
        K = self.kernel_size
        S = self.stride
        P = self.padding
        OP = self.output_padding
        H_out = (H_in - 1) * S - 2 * P + K + OP
        W_out = (W_in - 1) * S - 2 * P + K + OP

        dev = x.device
        dtype = x.dtype
        out = torch.empty((Bc, C_out, H_out, W_out), device=dev, dtype=dtype)
        w = self.deconv.weight
        bias_buf = self.deconv.bias

        BN = 32
        BM = 16
        grid1 = (C_out // BM, H_out // BN, W_out)
        _conv_transpose_kernel[grid1](
            x, w, bias_buf, out,
            Bc, C_in, C_out, H_in, W_in, H_out, W_out,
            K, S, P,
            BM=BM, BN=BN,
        )

        ph = H_out // 2
        pw = W_out // 2
        pooled = torch.empty((Bc, C_out, ph, pw), device=dev, dtype=dtype)
        grid2 = (C_out // BM, ph, pw)
        _relu_maxpool_kernel[grid2](
            out, pooled,
            Bc, C_out, H_out, W_out, ph, pw,
            BM=BM, BN=16,
        )
        return pooled
