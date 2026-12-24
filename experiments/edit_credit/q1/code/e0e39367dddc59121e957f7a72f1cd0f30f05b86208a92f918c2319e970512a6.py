import torch
import torch.nn as nn
import triton
import triton.language as tl


# ----------------------------------------------------------------------------
# Kernel A: ConvTranspose2d (transposed convolution) + ReLU, fused.
# One program computes a single (N, H', W') output pixel over all out_channels.
#   out[n, oc, h', w'] = bias[oc] + sum_{ic,ky,kx} W[oc,ic,ky,kx] * x[n,ic,h',w']
#   where h' = ky*S - pad + iy  ->  iy = (h' + pad - ky*S) / S   (S stride)
#        w' = kx*S - pad + ix  ->  ix = (w' + pad - kx*S) / S
# Output is stored fp32; ReLU applied in-kernel.
# ----------------------------------------------------------------------------
@triton.jit
def _deconv_relu_kernel(
    X, W, B, OUT,
    N, C, H, Wd, HOUT, WOUT,
    KC, KS, PAD, S,
    BLOCK_OC: tl.constexpr,
):
    pid = tl.program_id(0)
    h = pid % WOUT
    tmp = pid // WOUT
    hrow = tmp % HOUT
    n = tmp // HOUT

    oc = tl.arange(0, BLOCK_OC)

    acc = tl.load(B + oc).to(tl.float32)

    for ic in range(C):
        for ky in range(KC):
            iy = hrow + PAD - ky * S
            oky = (iy >= 0) & (iy < H)
            for kx in range(KS):
                ix = h + PAD - kx * S
                okx = (ix >= 0) & (ix < Wd)
                ok = oky & okx
                xv = tl.load(X + n * (C * H * Wd) + ic * (H * Wd) + iy * Wd + ix,
                             mask=ok, other=0.0).to(tl.float32)
                wv = tl.load(W + (oc * C + ic) * (KC * KS) + ky * KS + kx).to(tl.float32)
                acc += xv * wv

    acc = tl.maximum(acc, 0.0)  # ReLU
    tl.store(OUT + n * (BLOCK_OC * HOUT * WOUT) + oc * (HOUT * WOUT) + hrow * WOUT + h,
             acc, mask=oc < BLOCK_OC)


# ----------------------------------------------------------------------------
# Kernel B: MaxPool2d(kernel=2, stride=2).
#   pooled[n, oc, i, j] = max over (dy,dx) of up[n, oc, 2*i+dy, 2*j+dx]
# One program computes a single (N, i, j) pooled pixel over all out_channels.
# ----------------------------------------------------------------------------
@triton.jit
def _maxpool_kernel(
    UP, OUT,
    N, C, H, Wd,
    BLOCK_OC: tl.constexpr,
):
    pid = tl.program_id(0)
    j = pid % Wd          # j in [0, Wd)
    tmp = pid // Wd
    i = tmp % H           # i in [0, H)
    n = tmp // H

    oc = tl.arange(0, BLOCK_OC)
    dy = tl.arange(0, 2)
    dx = tl.arange(0, 2)

    m = -float("inf")
    for dyv in tl.static_range(2):
        for dxv in tl.static_range(2):
            row = 2 * i + dyv
            col = 2 * j + dxv
            val = tl.load(UP + n * (C * H * Wd) + oc * (H * Wd) + row * Wd + col,
                          mask=oc < BLOCK_OC, other=-float("inf")).to(tl.float32)
            m = tl.maximum(m, val)

    tl.store(OUT + n * (BLOCK_OC * H * Wd) + oc * (H * Wd) + i * Wd + j,
             m, mask=oc < BLOCK_OC)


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
        self.has_bias = bias

        # Build weight / bias in the same way as nn.ConvTranspose2d so that the
        # candidate matches the reference numerically.
        weight = torch.randn(out_channels, in_channels, kernel_size, kernel_size)
        self.register_buffer("weight", weight)
        if bias:
            b = torch.zeros(out_channels)
        else:
            b = torch.zeros(1)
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
        HP = HOUT // 2
        WP = WOUT // 2

        dev = x.device
        x32 = x.contiguous().to(torch.float32)
        w32 = self.weight.contiguous().to(torch.float32)
        b32 = self.bias.contiguous().to(torch.float32)

        up = torch.empty((N, OC, HOUT, WOUT), device=dev, dtype=torch.float32)
        gridA = (N * HOUT * WOUT,)
        _deconv_relu_kernel[gridA](
            x32, w32, b32, up,
            N, C, H, Wd, HOUT, WOUT,
            K, K, PAD, S,
            BLOCK_OC=OC,
        )

        pooled = torch.empty((N, OC, HP, WP), device=dev, dtype=torch.float32)
        gridB = (N * HP * WP,)
        _maxpool_kernel[gridB](
            up, pooled,
            N, OC, HP, WP,
            BLOCK_OC=OC,
        )
        return pooled


if __name__ == "__main__":
    # quick self-check against the reference operator (runnable on CPU)
    import sys
    try:
        from reference import Model as Ref, get_inputs, get_init_inputs
    except Exception:
        sys.exit("reference import failed")
    args = get_init_inputs()
    ref = Ref(*args)
    cand = ModelNew(*args)
    # copy reference weight/bias into candidate for a numeric comparison
    with torch.no_grad():
        cand.weight.copy_(ref.deconv.weight)
        cand.bias.copy_(ref.deconv.bias)
    inp = get_inputs()
    r = ref(inp)
    c = cand(inp)
    print("ref shape", tuple(r.shape), "cand shape", tuple(c.shape))
    print("max abs diff", (r - c).abs().max().item())
