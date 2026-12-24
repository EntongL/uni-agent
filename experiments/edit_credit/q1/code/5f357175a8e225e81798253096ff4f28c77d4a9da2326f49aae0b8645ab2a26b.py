import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Fused transposed-convolution + ReLU + 2x2 MaxPool, one Triton kernel.
#
# Row-wise formulation: each program handles one output image row (h) for one
# batch element, across ALL output channels and ALL output columns.
#   deconv[n, oc, h, w] = bias[oc] + sum_{ky,kx,ic} x[n, ic, h+PAD-ky*S, w+PAD-kx*S] * W[oc, ic, ky, kx]
#   relu  = max(deconv, 0)
#   pooled[n, oc, i, j] = max over (dy,dx) in {0,1}^2 of relu[n, oc, 2*i+dy, 2*j+dx]
#
# We keep the whole row (WOUT) in registers as a 1-D vector and accumulate a
# (BLOCK_OC, BLOCK_W) tile over the in_channels x taps, so both the oc and ic
# dimensions vectorize cleanly (no huge GEMM, no separate maxpool kernel).
# Grid = (N * HOUT,)  (one program per output row) -> far below the 65535 limit.
#
# KC/KS/C are passed as constexpr so tl.static_range has compile-time bounds.
# ---------------------------------------------------------------------------
@triton.jit
def _deconv_relu_pool_kernel(
    X, W, B, OUT,
    N, H, Wd, HOUT, WOUT,
    KC: tl.constexpr, KS: tl.constexpr, C: tl.constexpr,
    PAD: tl.constexpr, S: tl.constexpr,
    OC,
    WP,          # = WOUT // 2  (pool width)
    HAS_BIAS: tl.constexpr,
    BLOCK_OC: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    pid = tl.program_id(0)
    n = pid // HOUT
    h = pid % HOUT

    oc = tl.arange(0, BLOCK_OC)
    oc_mask = oc < OC
    w = tl.arange(0, BLOCK_W)
    w_mask = w < WOUT

    # bias broadcast to (BLOCK_OC, BLOCK_W)
    if HAS_BIAS:
        bvec = tl.load(B + oc, mask=oc_mask, other=0.0).to(tl.float32)
        acc = tl.broadcast_to(bvec[:, None], (BLOCK_OC, BLOCK_W))
    else:
        acc = tl.zeros((BLOCK_OC, BLOCK_W), tl.float32)

    # deconv + ReLU + 2x2 MaxPool folded together.
    for ky in tl.static_range(KC):
        iy = h + PAD - ky * S
        for kx in tl.static_range(KS):
            ix = w + PAD - kx * S
            ok = (iy >= 0) & (iy < H) & (ix >= 0) & (ix < Wd) & w_mask
            for ic in tl.static_range(C):
                # x[n, ic, iy, ix] -> (BLOCK_W,)
                xv = tl.load(X + n * (C * H * Wd) + ic * (H * Wd) + iy * Wd + ix,
                             mask=ok, other=0.0).to(tl.float32)
                # W[oc, ic, ky, kx] -> (BLOCK_OC,)
                wv = tl.load(W + oc * (C * KC * KS) + ic * (KC * KS) + ky * KS + kx,
                            mask=oc_mask, other=0.0).to(tl.float32)
                acc += wv[:, None] * xv[None, :]
                acc = tl.maximum(acc, 0.0)  # ReLU after every tap

    # fold the 2x2 MaxPool over the (oc, w) tile: w = 2*j + dx, i = h//2, dy = h%2
    i = h // 2
    dy = h % 2
    for dx in tl.static_range(2):
        j = w // 2
        ok2 = (dy == 0) & (dx == 0) & (j < WP) & w_mask
        pooled = tl.load(OUT + n * (OC * (HOUT // 2) * WP)
                         + oc[:, None] * ((HOUT // 2) * WP)
                         + i * WP + j[None, :],
                         mask=ok2, other=float("-inf")).to(tl.float32)
        pooled = tl.maximum(pooled, acc)
        tl.store(OUT + n * (OC * (HOUT // 2) * WP)
                 + oc[:, None] * ((HOUT // 2) * WP)
                 + i * WP + j[None, :],
                 pooled, mask=(oc_mask[:, None] & (j < WP)[None, :]))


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
        self.has_bias = bool(bias)

        weight = torch.randn(out_channels, in_channels, kernel_size, kernel_size)
        self.register_buffer("weight", weight)
        b = torch.zeros(out_channels) if bias else torch.zeros(1)
        self.register_buffer("bias", b)

    def forward(self, x):
        N, C, H, Wd = x.shape
        K = self.kernel_size
        S = self.stride
        PAD = self.padding
        OPAD = self.output_padding
        OC = self.out_channels

        HOUT = (H - 1) * S - 2 * PAD + K + OPAD
        WOUT = (Wd - 1) * S - 2 * PAD + K + OPAD
        HP = (HOUT + 1) // 2
        WP = (WOUT + 1) // 2

        dev = x.device
        x32 = x.contiguous().to(torch.float32)
        w32 = self.weight.contiguous().to(torch.float32)
        b32 = self.bias.contiguous().to(torch.float32)

        pooled = torch.empty((N, OC, HP, WP), device=dev, dtype=torch.float32)

        grid = (N * HOUT,)
        _deconv_relu_pool_kernel[grid](
            x32, w32, b32, pooled,
            N, H, Wd, HOUT, WOUT,
            K, K, C,
            PAD, S,
            OC,
            WP,
            HAS_BIAS=self.has_bias,
            BLOCK_OC=triton.next_power_of_2(OC),
            BLOCK_W=triton.next_power_of_2(WOUT),
        )
        return pooled


if __name__ == "__main__":
    import sys
    try:
        from reference import Model as Ref, get_inputs, get_init_inputs
    except Exception:
        sys.exit("reference import failed")
    args = get_init_inputs()
    ref = Ref(*args)
    cand = ModelNew(*args)
    with torch.no_grad():
        cand.weight.copy_(ref.deconv.weight)
        cand.bias.copy_(ref.deconv.bias)
    inp = get_inputs()
    r = ref(inp)
    c = cand(inp)
    print("ref shape", tuple(r.shape), "cand shape", tuple(c.shape))
    print("max abs diff", (r - c).abs().max().item())
