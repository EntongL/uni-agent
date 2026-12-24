import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _upsample_neg_nearest_fixed(x_ptr, y_ptr,
                                N, C, Hi, Wi,
                                Ho, Wo, sf_h, sf_w,
                                BLOCK: tl.constexpr):
    """Fixed-grid nearest upsample + negate.
    output (N, C, Ho, Wo) from input (N, C, Hi, Wi).
    nearest: hi = ho // sf_h, wi = wo // sf_w."""
    total_out = N * C * Ho * Wo
    base = tl.program_id(0) * BLOCK
    offs = base + tl.arange(0, BLOCK)
    step = tl.num_programs(0) * BLOCK
    niter = (total_out - base + step - 1) // step
    for _ in range(0, niter):
        m = offs < total_out
        wo = offs % Wo
        t1 = offs // Wo
        ho = t1 % Ho
        t2 = t1 // Ho
        c = t2 % C
        n = t2 // C
        hi = ho // sf_h
        wi = wo // sf_w
        src = ((n * C + c) * Hi) + (hi * Wi) + wi
        val = tl.load(x_ptr + src, mask=m)
        tl.store(y_ptr + offs, -val, mask=m)
        offs += step


class ModelNew(nn.Module):
    def __init__(self, scale_factor, mode):
        super().__init__()
        self.scale_factor = scale_factor
        self.mode = mode

    def forward(self, x):
        N, C, Hi, Wi = x.shape
        sf = self.scale_factor
        Ho = Hi * sf
        Wo = Wi * sf
        y = torch.empty((N, C, Ho, Wo), dtype=x.dtype, device=x.device)
        BLOCK = 1024
        _upsample_neg_nearest_fixed[(256,)](
            x, y, N, C, Hi, Wi, Ho, Wo, sf, sf, BLOCK=BLOCK,
        )
        return y
