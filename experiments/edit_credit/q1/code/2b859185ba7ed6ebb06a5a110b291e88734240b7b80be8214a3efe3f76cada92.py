import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _conv2d_relu_kernel(X, W, Y,
                        N, H, Wd, Oh, Ow, stride, pad,
                        C: tl.constexpr, kH: tl.constexpr, kW: tl.constexpr,
                        BM: tl.constexpr, BN: tl.constexpr):
    """Implicit-GEMM Conv2d (NCHW, arbitrary stride/padding) + ReLU.

    One program computes a (BM, BN) output tile: BM = spatial positions
    (oh, ow) for one batch item, BN = output channels.  The receptive field
    is a (kH*kW) spatial window gathered from the input; the (c, kh, kw)
    reduction is done as padded tl.dot tiles of size (BM, BN).
    """
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    n = pid_m // (Oh * Ow)
    rem = pid_m % (Oh * Ow)
    oh = rem // Ow
    ow = rem % Ow

    rm = pid_n * BN + tl.arange(0, BN)
    cm = tl.arange(0, BM)

    # input spatial window for this output tile
    ih0 = oh * stride - pad
    iw0 = ow * stride - pad
    ih = ih0 + cm[:, None]
    iw = iw0 + cm[None, :]
    in_mask = (ih >= 0) & (ih < H) & (iw >= 0) & (iw < Wd)

    # padded weight window (BN, kW) with out-of-range kh zeroed
    kh_win = tl.arange(0, BN)[:, None] // kW
    kw_win = tl.arange(0, BN)[:, None] % kW
    kmask = tl.where(kh_win < kH, 1.0, 0.0)

    base = X + n * C * H * Wd
    acc = tl.zeros((BM, BN), dtype=X.dtype.element_ty)
    for c in tl.static_range(C):
        for kh in tl.static_range(kH):
            for kw in tl.static_range(kW):
                x = tl.load(base + (c * H + ih) * Wd + iw, mask=in_mask, other=0.0)
                w = tl.load(W + ((rm * C + c) * kH + kh) * kW + kw)
                acc += tl.dot(x, w[:, None] * kmask)

    acc = tl.maximum(acc, 0.0)
    out_base = Y + n * (Oh * Ow) * (pid_n * BN) + oh * Ow + ow
    out_off = rm[None, :] * (Oh * Ow) + cm[:, None]
    out_mask = rm[None, :] < BN
    tl.store(out_base + out_off, acc, mask=out_mask)


@triton.jit
def _minimum_kernel(X, Y, total, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total
    x = tl.load(X + offs, mask=mask)
    y = tl.minimum(x, 0.5)
    tl.store(Y + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, layer_config):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding),
            nn.ReLU(),
        )
        for _ in range(layer_config[0]):
            self.layers.append(nn.Conv2d(out_channels, out_channels, kernel_size, stride=1, padding=padding))
            self.layers.append(nn.ReLU())

    def forward(self, x):
        # Conv2d + ReLU blocks computed by a Triton implicit-GEMM kernel.
        for layer in self.layers:
            if isinstance(layer, nn.Conv2d):
                w = layer.weight
                C = w.shape[1]
                kH = w.shape[2]
                kW = w.shape[3]
                N, _, H, Wd = x.shape
                Oh = (H + 2 * layer.padding[0] - kH) // layer.stride[0] + 1
                Ow = (Wd + 2 * layer.padding[1] - kW) // layer.stride[1] + 1
                BM = 32
                BN = 32
                grid = (N * Oh * Ow // BM, triton.cdiv(C * kH * kW, BN))
                out = torch.empty((N, C, Oh, Ow), dtype=x.dtype, device=x.device)
                _conv2d_relu_kernel[grid](
                    x, w, out, N, H, Wd, Oh, Ow,
                    layer.stride[0], layer.padding[0],
                    C=C, kH=kH, kW=kW, BM=BM, BN=BN,
                )
                x = out
            else:
                x = F.relu(x)
        # torch.minimum(x, 0.5) via a Triton elementwise kernel.
        total = x.numel()
        y = torch.empty_like(x)
        BLOCK = 256
        _minimum_kernel[(triton.cdiv(total, BLOCK),)](x, y, total, BLOCK=BLOCK)
        return y
