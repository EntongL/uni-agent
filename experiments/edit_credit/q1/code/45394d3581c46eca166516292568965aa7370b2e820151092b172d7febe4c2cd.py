import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _deconv_kernel(X, W, B, OUT,
                   IC, OC, H, Wd,
                   K, S, P, OP,
                   H_OUT, W_OUT,
                   BLK: tl.constexpr):
    """Direct ConvTranspose2d.
    X: [B, IC, H, Wd]
    W: [OC, IC, K, K]
    B: [OC]
    OUT: [B, OC, H_OUT, W_OUT]   (pre-zeroed)
    grid: (B, H_OUT, W_OUT)  ; loop over OC
    """
    b = tl.program_id(0)
    h = tl.program_id(1)
    w = tl.program_id(2)

    c = tl.arange(0, BLK)
    cmask = c < IC

    for oc in range(OC):
        acc = tl.load(B + oc)
        for i in range(K):
            for j in range(K):
                ih = (h - i) // S
                iw = (w - j) // S
                ih_valid = ((h - i) % S) == 0
                iw_valid = ((w - j) % S) == 0
                in_bounds = (ih >= 0) & (ih < H) & (iw >= 0) & (iw < Wd) & ih_valid & iw_valid

                xmask = in_bounds & cmask
                x_off = ((b * IC + c) * H + ih) * Wd + iw
                xv = tl.load(X + x_off, mask=xmask, other=0.0)
                w_off = ((oc * IC + c) * K + i) * K + j
                wv = tl.load(W + w_off, mask=cmask, other=0.0)
                acc += tl.sum(xv * wv)

        tl.store(OUT + ((b * OC + oc) * H_OUT + h) * W_OUT + w, acc)


@triton.jit
def _relu_pool_kernel(DECONV, OUT,
                      IC, OC, H, Wd,
                      K, S, P, OP,
                      H_OUT, W_OUT,
                      H_POOL, W_POOL,
                      OCB: tl.constexpr):
    """Fused ReLU + MaxPool2d(kernel=2, stride=2).
    DECONV: [B, OC, H_OUT, W_OUT] (full padded deconv output)
    OUT: [B, OC, H_POOL, W_POOL]
    grid: (B, H_POOL, W_POOL)  ; vectorize over OC
    """
    b = tl.program_id(0)
    h = tl.program_id(1)
    w = tl.program_id(2)

    oc = tl.arange(0, OCB)
    ocmask = oc < OC

    base = DECONV + (b * OC) * (H_OUT * W_OUT) + h * (2 * W_OUT) + w * 2

    acc = tl.zeros((OCB,), dtype=DECONV.dtype.element_ty)
    for i in tl.static_range(2):
        for j in tl.static_range(2):
            v = tl.load(base + i * W_OUT + j + oc[:, None] * (H_OUT * W_OUT),
                        mask=ocmask[:, None], other=float('-inf'))
            acc = tl.maximum(acc, v)

    tl.store(OUT + (b * OC) * (H_POOL * W_POOL) + h * (2 * W_POOL) + w * 2 + oc[:, None] * (H_POOL * W_POOL),
             acc, mask=ocmask[:, None])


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
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            padding=padding,
            output_padding=output_padding,
            bias=bias,
        )

    def forward(self, x):
        x = x.contiguous()
        B, IC, H, Wd = x.shape
        OC = self.out_channels
        K = self.kernel_size
        S = self.stride
        P = self.padding
        OP = self.output_padding

        H_OUT = (H - 1) * S - 2 * P + K + OP
        W_OUT = (Wd - 1) * S - 2 * P + K + OP
        H_POOL = (H_OUT - 2) // 2 + 1
        W_POOL = (W_OUT - 2) // 2 + 1

        dev = x.device
        dtype = x.dtype

        deconv_out = torch.empty((B, OC, H_OUT, W_OUT), device=dev, dtype=dtype)
        out = torch.empty((B, OC, H_POOL, W_POOL), device=dev, dtype=dtype)

        w = self.deconv.weight
        b = self.deconv.bias

        grid1 = (B, H_OUT, W_OUT)
        _deconv_kernel[grid1](
            x, w, b, deconv_out,
            IC, OC, H, Wd,
            K, S, P, OP,
            H_OUT, W_OUT,
            BLK=max(16, triton.next_power_of_2(IC)),
        )

        grid2 = (B, H_POOL, W_POOL)
        _relu_pool_kernel[grid2](
            deconv_out, out,
            IC, OC, H, Wd,
            K, S, P, OP,
            H_OUT, W_OUT,
            H_POOL, W_POOL,
            OCB=max(16, triton.next_power_of_2(OC)),
        )

        return out
