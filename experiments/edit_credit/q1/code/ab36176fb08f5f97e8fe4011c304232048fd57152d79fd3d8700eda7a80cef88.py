import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _deconv_relu_pool_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    CIN, H, W, OUTC,
    FWH, FWW, OWH, OWW,
    S, P, OP,
    K,
    BLOCK_C, BLOCK_OC, BLOCK_X, BLOCK_Y,
    HAS_BIAS,
):
    pid_oc = tl.program_id(0)
    pid_x = tl.program_id(1)
    pid_y = tl.program_id(2)
    pid_c = tl.program_id(3)

    b = pid_y // OWH
    oy = pid_y % OWH

    oc0 = pid_oc * BLOCK_OC
    c0 = pid_c * BLOCK_C

    oc = oc0 + tl.arange(0, BLOCK_OC)
    c = c0 + tl.arange(0, BLOCK_C)
    x0 = pid_x * BLOCK_X
    y0 = pid_y * BLOCK_Y

    xidx = x0 + tl.arange(0, BLOCK_X)
    yidx = y0 + tl.arange(0, BLOCK_Y)
    kx = tl.arange(0, K)
    ky = tl.arange(0, K)

    # deconv scatter: feature pixel (y, x) receives contribution from
    #   x[c, y//S - P + ky, x//S - P + kx] * w[oc, c, ky, kx]
    # (x//S == (x - OP) // S because OP < S for the supported config).
    acc = tl.zeros((BLOCK_OC, BLOCK_Y, BLOCK_X), dtype=tl.float32)
    for kyv in tl.static_range(K):
        for kxv in tl.static_range(K):
            iy = yidx // S - P + kyv
            ix = xidx // S - P + kxv
            xm = (iy[:, None] >= 0) & (iy[:, None] < H) & (ix[None, :] >= 0) & (ix[None, :] < W)
            xv = tl.load(
                x_ptr + b * (CIN * H * W) + c[:, None, None] * (H * W) + (iy[:, None] * W + ix[None, :]),
                mask=(c[:, None, None] < CIN) & xm[:, :, None],
                other=0.0,
            )  # [C, Y, X]

            woff = oc[:, None, None] * (CIN * K * K) \
                + c[None, :, None] * (K * K) \
                + kyv * K + kxv
            wm = (oc[:, None, None] < OUTC) & (c[None, :, None] < CIN)
            wv = tl.load(w_ptr + woff, mask=wm, other=0.0)  # [OC, C]

            acc += tl.sum(xv * wv[:, :, None], axis=1)  # [OC, Y, X]

    if HAS_BIAS:
        bv = tl.load(b_ptr + oc, mask=oc < OUTC, other=0.0)
        acc += bv[:, None, None]
    acc = tl.maximum(acc, 0.0)  # ReLU

    # 2x2 max pool over the feature map -> pooled output pixel (oy, x)
    pooled = tl.max(tl.max(acc, axis=1), axis=2)  # [OC]
    om = (oc < OUTC) & (xidx < OWW) & (oy < OWH)
    tl.store(out_ptr + (b * OUTC + oc) * (OWW * OWH) + oy * OWW + xidx, pooled, mask=om)


def _grid(B, OUTC, OWH, OWW, K, P, OP, S, BLOCK_C, BLOCK_OC, BLOCK_X, BLOCK_Y):
    return (
        triton.cdiv(OUTC, BLOCK_OC),
        triton.cdiv(OWW, BLOCK_X),
        B * OWH,
        triton.cdiv(K, BLOCK_C),
    )


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.output_padding = output_padding
        self.has_bias = bias
        self.weight = nn.Parameter(torch.randn(in_channels, out_channels, kernel_size, kernel_size))
        self.bias = nn.Parameter(torch.randn(out_channels)) if bias else None

    def forward(self, x):
        B, CIN, H, W = x.shape
        OUTC = self.out_channels
        K = self.kernel_size
        S = self.stride
        P = self.padding
        OP = self.output_padding
        FWH = (H - 1) * S - 2 * P + K + OP
        FWW = (W - 1) * S - 2 * P + K + OP
        OWH = FWH // 2
        OWW = FWW // 2

        out = torch.empty((B, OUTC, OWH, OWW), dtype=x.dtype, device=x.device)

        x = x.contiguous()
        w = self.weight.contiguous()
        bias = self.bias.contiguous() if self.bias is not None else w

        BLOCK_C = max(1, triton.next_power_of_2(CIN))
        BLOCK_OC = triton.next_power_of_2(OUTC)
        BLOCK_X = min(triton.next_power_of_2(OWW), 64)
        BLOCK_Y = min(triton.next_power_of_2(OWH), 64)

        _deconv_relu_pool_kernel[_grid(B, OUTC, OWH, OWW, K, P, OP, S, BLOCK_C, BLOCK_OC, BLOCK_X, BLOCK_Y)](
            x, w, bias, out,
            CIN, H, W, OUTC,
            FWH, FWW, OWH, OWW,
            S, P, OP,
            K,
            BLOCK_C, BLOCK_OC, BLOCK_X, BLOCK_Y,
            1 if self.bias is not None else 0,
        )
        return out
