import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_unfold_kernel(
    x_ptr, out_ptr,
    H, W, B, NH, NW, P,
    Kh, Kw, d, ph, pw, sh, sw,
    C,
    BLOCK_C: tl.constexpr, BLOCK_K: tl.constexpr, BLOCK_W: tl.constexpr,
):
    pid = tl.program_id(0)
    # one program per (n, i, j); loops over P
    j = pid % NW
    i = (pid // NW) % NH
    n = (pid // (NW * NH)) % B
    n_in = n * (C * H * W)
    n_out = n * (C * Kh * Kw) * P

    c = tl.arange(0, BLOCK_C)
    k = tl.arange(0, BLOCK_K)
    w = tl.arange(0, BLOCK_W)

    # padded-image coordinates of each (k, w) pixel
    in_h = (i * sh) + k * d - ph                      # [K]
    in_w = (j * sw) + w * d - pw                      # [W]
    valid_h = (in_h >= 0) & (in_h < H)                # [K]
    valid_w = (in_w >= 0) & (in_w < W)                # [W]

    c3 = c[:, None, None]
    k3 = k[None, :, None]
    w3 = w[None, None, :]
    win_idx = (c3 * Kh + k3) * Kw + w3                # [C,K,W]
    ok = (valid_h[None, :, None] & valid_w[None, None, :]) & (c < C)

    # in-image element offset per (c,k,w): c*H*W + in_h*W + in_w
    base3 = c3 * H * W + (in_h[None, :, None] * W) + (in_w[None, None, :])
    out_col = win_idx * P                              # [C,K,W]

    for p in range(P):
        vals = tl.load(x_ptr + n_in + p * (C * H * W) + base3, mask=ok, other=0.0)
        vals = tl.maximum(vals, 0.0)
        tl.store(out_ptr + n_out + out_col + p, vals, mask=ok)


class ModelNew(nn.Module):
    def __init__(self, kernel_size, dilation, padding, stride):
        super().__init__()
        self.kernel_size = kernel_size
        self.dilation = dilation
        self.padding = padding
        self.stride = stride

    def forward(self, x):
        B, C, H, W = x.shape
        K = self.kernel_size
        d = self.dilation
        ph = pw = self.padding
        sh = sw = self.stride
        NH = (H + 2 * ph - d * (K - 1) - 1) // sh + 1
        NW = (W + 2 * pw - d * (K - 1) - 1) // sw + 1
        P = NH * NW
        out = torch.empty((B, C * K * K, P), dtype=x.dtype, device=x.device)

        def np2(n):
            m = 1
            while m < n:
                m *= 2
            return m

        BC, BK, BW = np2(C), np2(K), np2(K)
        grid = (B * NH * NW,)
        _relu_unfold_kernel[grid](
            x, out, H, W, B, NH, NW, P, K, K, d, ph, pw, sh, sw, C,
            BLOCK_C=BC, BLOCK_K=BK, BLOCK_W=BW,
        )
        return out
