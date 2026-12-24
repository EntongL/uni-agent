import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv_transpose_kernel(
    X, W, B, OUT,
    Bc, C_in, C_out, H_in, W_in, H_out, W_out,
    S, P, KK,
    BM: tl.constexpr,
):
    # 3D grid: (oc_blocks*H_out, batch, w_out).
    # Each program computes one (oc_tile, batch, h, w) output column of shape [BM].
    # The (ky, kx) taps are flattened into a single loop of length KK=K*K so the
    # static loop depth stays shallow (the Ascend codegen aborts on deeply nested
    # static loops).
    p = tl.program_id(0)
    b = tl.program_id(1)
    w_out = tl.program_id(2)

    nblk = C_out // BM
    h_out = p // nblk
    pid = p - h_out * nblk

    oc_idx = pid * BM + tl.arange(0, BM)   # [BM]
    oc_mask = oc_idx < C_out

    x_base = X + b * (C_in * H_in * W_in)
    w_base = W + oc_idx * (C_in * KK)      # [BM]

    acc = tl.zeros((BM,), dtype=tl.float32)
    for ic in range(C_in):
        xoff = ic * (H_in * W_in)
        woff = ic * KK
        for t in range(KK):
            ky = t // 3
            kx = t % 3
            ioy = h_out * S + ky - P
            iox = w_out * S + kx - P
            in_mask = (ioy >= 0) & (ioy < H_in) & (iox >= 0) & (iox < W_in)
            x = tl.load(x_base + xoff + ioy * W_in + iox,
                        mask=in_mask, other=0.0)
            w = tl.load(w_base + woff + t)
            acc += x * w

    bias = tl.load(B + oc_idx, mask=oc_mask, other=0.0)
    acc += bias

    out_ptrs = OUT + b * (C_out * H_out * W_out) + oc_idx * (H_out * W_out) \
        + h_out * W_out + w_out
    tl.store(out_ptrs, acc, mask=oc_mask)


@triton.jit
def _relu_maxpool_kernel(
    IN, OUT,
    Bc, C, H, W, Hh, Ww,
    BM: tl.constexpr,
):
    # 3D grid: (oc_blocks*oh, batch, ow). Each program outputs one [BM] column.
    # The 2x2 pool window is read as four scalars to keep UB pressure low.
    p = tl.program_id(0)
    b = tl.program_id(1)
    ow = tl.program_id(2)

    nblk = C // BM
    oh = p // nblk
    pid = p - oh * nblk

    oc_idx = pid * BM + tl.arange(0, BM)   # [BM]
    oc_mask = oc_idx < C

    iy0 = oh * 2
    iy1 = oh * 2 + 1
    ix0 = ow * 2
    ix1 = ow * 2 + 1

    in_base = IN + b * (C * H * W)
    off = oc_idx * (H * W)

    m00 = tl.load(in_base + off + iy0 * W + ix0, mask=oc_mask, other=0.0)
    m01 = tl.load(in_base + off + iy0 * W + ix1, mask=oc_mask, other=0.0)
    m10 = tl.load(in_base + off + iy1 * W + ix0, mask=oc_mask, other=0.0)
    m11 = tl.load(in_base + off + iy1 * W + ix1, mask=oc_mask, other=0.0)

    m = m00
    m = tl.maximum(m, m01)
    m = tl.maximum(m, m10)
    m = tl.maximum(m, m11)
    m = tl.maximum(m, 0.0)  # ReLU

    out_ptrs = OUT + b * (C * Hh * Ww) + oc_idx * (Hh * Ww) + oh * Ww + ow
    tl.store(out_ptrs, m, mask=oc_mask)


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

        BM = 16
        nblk = C_out // BM
        grid1 = (nblk * H_out, Bc, W_out)
        _conv_transpose_kernel[grid1](
            x, w, bias_buf, out,
            Bc, C_in, C_out, H_in, W_in, H_out, W_out,
            S, P, K * K,
            BM=BM,
        )

        ph = H_out // 2
        pw = W_out // 2
        pooled = torch.empty((Bc, C_out, ph, pw), device=dev, dtype=dtype)
        grid2 = (nblk * ph, Bc, pw)
        _relu_maxpool_kernel[grid2](
            out, pooled,
            Bc, C_out, H_out, W_out, ph, pw,
            BM=BM,
        )
        return pooled
