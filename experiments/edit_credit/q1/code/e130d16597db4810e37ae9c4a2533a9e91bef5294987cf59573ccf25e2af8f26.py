import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _deconv_relu_pool_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    N, C, H, W,
    K, KH, KW,
    OUT_H, OUT_W,
    sH, sW, p, opad,
    POOL_H, POOL_W,
    BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr,
    HAS_BIAS: tl.constexpr,
):
    pid_nk = tl.program_id(0)
    pid_ph = tl.program_id(1)
    pid_pw = tl.program_id(2)

    pid_n = pid_nk // K
    pid_oc = pid_nk % K

    offs_h = pid_ph * BLOCK_H + tl.arange(0, BLOCK_H)
    offs_w = pid_pw * BLOCK_W + tl.arange(0, BLOCK_W)
    h_mask = offs_h < POOL_H
    w_mask = offs_w < POOL_W
    valid = h_mask[:, None] & w_mask[None, :]

    acc = tl.zeros((BLOCK_H, BLOCK_W), dtype=out_ptr.dtype.element_ty)

    for ic in range(0, C):
        for kh in range(0, KH):
            for kw in range(0, KW):
                wv = tl.load(w_ptr + (pid_oc * C + ic) * KH * KW + kh * KW + kw)
                # deconv output position (y, x) = ic*stride + (kh-1) - p + kh - p = ic*s + kh - 1 - p
                y = ic * sH + kh - 1 - p
                x = ic * sW + kw - 1 - p
                # 2x2 pooling block: top-left (py, px); element (py+dy, px+dx)
                py = y // 2
                px = x // 2
                dy = y % 2
                dx = x % 2
                gh = py * BLOCK_H + dy
                gw = px * BLOCK_W + dx
                # input index
                ih = gh // sH
                iw = gw // sW
                vh = (gh % sH) == 0
                vw = (gw % sW) == 0
                inb = (ih >= 0) & (ih < H) & (iw >= 0) & (iw < W)
                ok = inb & vh & vw
                xv = tl.load(
                    x_ptr + (pid_n * C + ic) * H * W + ih * W + iw,
                    mask=ok, other=0.0,
                )
                acc += xv * wv

    if HAS_BIAS:
        bv = tl.load(b_ptr + pid_oc)
        acc += bv
    acc = tl.maximum(acc, 0.0)  # ReLU

    tl.store(
        out_ptr + ((pid_n * K + pid_oc) * POOL_H + offs_h[:, None]) * POOL_W + offs_w[None, :],
        acc,
        mask=valid,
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

        self.weight = nn.Parameter(
            torch.empty(out_channels, in_channels, kernel_size, kernel_size, dtype=torch.float32)
        )
        self.bias = None
        if bias:
            self.bias = nn.Parameter(torch.empty(out_channels, dtype=torch.float32))

        # init to match nn.ConvTranspose2d defaults
        with torch.no_grad():
            nn.init.kaiming_uniform_(self.weight, a=5 ** 0.5)
            if self.bias is not None:
                fan_in = in_channels * kernel_size * kernel_size
                bound = 1 / (fan_in ** 0.5)
                nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x):
        N, C, H, W = x.shape
        K = self.out_channels
        KH = KW = self.kernel_size
        sH = sW = self.stride
        p = self.padding
        opad = self.output_padding
        OUT_H = (H - 1) * sH - 2 * p + opad + KH
        OUT_W = (W - 1) * sW - 2 * p + opad + KW
        POOL_H = OUT_H // 2
        POOL_W = OUT_W // 2

        out = torch.empty((N, K, POOL_H, POOL_W), device=x.device, dtype=x.dtype)

        BLOCK_H = 16
        BLOCK_W = 16
        grid = (N * K, triton.cdiv(POOL_H, BLOCK_H), triton.cdiv(POOL_W, BLOCK_W))
        _deconv_relu_pool_kernel[grid](
            x, self.weight, self.bias if self.bias is not None else x, out,
            N, C, H, W, K, KH, KW, OUT_H, OUT_W, sH, sW, p, opad, POOL_H, POOL_W,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
            HAS_BIAS=self.has_bias,
        )
        return out
