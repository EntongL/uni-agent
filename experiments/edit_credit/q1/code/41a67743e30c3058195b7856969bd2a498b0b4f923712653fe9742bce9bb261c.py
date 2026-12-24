import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cos_unfold_kernel(x_ptr, out_ptr,
                       N, C, H, W,
                       KH, KW,
                       BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    total = N * C * H * W
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total

    # padded unfold: output plane is (H+KH-1) x (W+KW-1)
    # channel c = i*KW + j, spatial p = t*W2 + (s + j)
    W2 = W + KW - 1
    H2 = H + KH - 1
    cd = C * H2 * W2
    p2 = offs % (H2 * W2)
    ch2 = offs // (H2 * W2)
    n = ch2 // cd
    c = ch2 % cd
    i = c // KW
    j = c % KW
    t = p2 // W2
    s = p2 % W2
    ih = t + i
    iw = s + j
    valid = (ih < H) & (iw < W)
    i_lin = n * (C * H * W) + c * (H * W) + ih * W + iw
    m2 = mask & valid
    v = tl.load(x_ptr + i_lin, mask=m2, other=0.0)
    v = tl.cos(v)
    tl.store(out_ptr + offs, v, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, feature_dim):
        super().__init__()
        self.feature_dim = feature_dim

    def forward(self, x):
        if isinstance(self.feature_dim, int):
            kd = (self.feature_dim, self.feature_dim)
        else:
            kd = tuple(self.feature_dim)
        kh, kw = kd

        n, c, h, w = x.shape
        oh, ow = h + kh - 1, w + kw - 1
        out = torch.empty((n, c * kh * kw, oh * ow), dtype=x.dtype, device=x.device)
        total = n * c * kh * kw * oh * ow
        BLOCK = 128
        grid = (triton.cdiv(total, BLOCK),)
        _cos_unfold_kernel[grid](
            x, out,
            n, c, h, w,
            kh, kw,
            BLOCK=BLOCK,
        )
        return out
