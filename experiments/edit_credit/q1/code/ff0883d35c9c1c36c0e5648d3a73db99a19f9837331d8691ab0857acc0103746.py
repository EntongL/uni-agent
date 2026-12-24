import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _groupnorm_kernel(x_ptr, w_ptr, b_ptr, out_ptr,
                      N, C, H, W,
                      eps,
                      AFFINE: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_c = tl.program_id(1)
    base = x_ptr + (pid_n * C + pid_c) * H * W

    # ---- pass 1: mean and var over the channel's flat H*W elements ----
    offs = tl.arange(0, 1024)
    mask = offs < H * W
    x = tl.load(base + offs, mask=mask, other=0.0)
    cnt = tl.sum(tl.where(mask, 1.0, 0.0))
    mean = tl.sum(x) / cnt
    dx = tl.where(mask, x - mean, 0.0)
    var = tl.sum(dx * dx) / cnt
    rstd = 1.0 / tl.sqrt(var + eps)

    # ---- pass 2: normalize and affine ----
    if AFFINE:
        w = tl.load(w_ptr + pid_c)
        b = tl.load(b_ptr + pid_c)
    y = (x - mean) * rstd
    if AFFINE:
        y = y * w + b
    tl.store(out_ptr + (pid_n * C + pid_c) * H * W + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps, affine=True):
        super().__init__()
        self.eps = eps
        self.affine = bool(affine)
        if self.affine:
            self.weight = nn.Parameter(torch.ones(num_features))
            self.bias = nn.Parameter(torch.zeros(num_features))

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        out = torch.empty_like(x)
        grid = (N, C)
        _groupnorm_kernel[grid](
            x,
            self.weight if self.affine else x,
            self.bias if self.affine else x,
            out,
            N, C, H, W,
            self.eps,
            AFFINE=self.affine,
        )
        return out
