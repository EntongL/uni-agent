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

    # inverse mapping from output linear index to input index
    Wd = H * W
    Cd = C * Wd
    W2 = W * 2
    H2 = H * W2
    t2 = offs // W2
    r = offs % W2
    c = r // W
    w = r % W
    i = (t2 * H + H - 1 - c) * Wd + (c * W + w)
    m2 = mask & (i < total)

    v = tl.load(x_ptr + i, mask=m2, other=0.0)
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
        out = torch.empty((n, c * kh * kw, h * w), dtype=x.dtype, device=x.device)
        total = n * c * h * w
        BLOCK = 128
        grid = (triton.cdiv(total, BLOCK),)
        _cos_unfold_kernel[grid](
            x, out,
            n, c, h, w,
            kh, kw,
            BLOCK=BLOCK,
        )
        return out
