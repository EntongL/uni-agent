import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_unfold_kernel(
    x_ptr, out_ptr,
    H, W, B, NH, NW,
    Kh, Kw, d, ph, pw, sh, sw,
    C,
    BLOCK_C: tl.constexpr, BLOCK_K: tl.constexpr, BLOCK_W: tl.constexpr,
):
    pid = tl.program_id(0)
    # one program per (n, i, j)
    j = pid % NW
    i = (pid // NW) % NH
    n = (pid // (NW * NH)) % B
    n_in = n * (C * H * W)
    n_out = n * (C * Kh * Kw) * (NH * NW)

    c = tl.arange(0, BLOCK_C)
    k = tl.arange(0, BLOCK_K)
    w = tl.arange(0, BLOCK_W)

    in_h = (i * sh) + k * d - ph                    # [K]
    in_w = (j * sw) + w * d - pw                    # [W]
    vh = (in_h >= 0) & (in_h < H)                   # [K]
    vw = (in_w >= 0) & (in_w < W)                   # [W]
    mc = c < C                                      # [C]

    c3 = c[:, None, None]
    k3 = k[None, :, None]
    w3 = w[None, None, :]
    base_in = c3 * (H * W) + (in_h[None, :, None] * W) + in_w[None, None, :]   # [C,K,W]
    okh = vh[None, :, None]                         # [1,K,1]
    okw = vw[None, None, :]                         # [1,1,W]
    okc = mc[:, None, None]                         # [C,1,1]
    win_idx = (c3 * Kh + k3) * Kw + w3              # [C,K,W]
    out_col = win_idx * (NH * NW)                   # [C,K,W]

    for p in range(NH * NW):
        vals = tl.load(x_ptr + n_in + p * (C * H * W) + base_in, mask=okh & okw & okc, other=0.0)
        vals = tl.maximum(vals, 0.0)
        tl.store(out_ptr + n_out + out_col + p, vals, mask=okh & okw & okc)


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
        out = torch.empty((B, C * K * K, NH * NW), dtype=x.dtype, device=x.device)

        def np2(n):
            m = 1
            while m < n:
                m *= 2
            return m

        _relu_unfold_kernel[(B * NH * NW,)](
            x, out, H, W, B, NH, NW, K, K, d, ph, pw, sh, sw, C,
            BLOCK_C=np2(C), BLOCK_K=np2(K), BLOCK_W=np2(K),
        )
        return out
