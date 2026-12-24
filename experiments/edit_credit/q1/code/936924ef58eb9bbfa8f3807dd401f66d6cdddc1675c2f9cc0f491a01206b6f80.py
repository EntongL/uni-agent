import torch
import torch.nn as nn
import triton
import triton.language as tl


# GroupNorm(num_groups=num_channels=C) is per-channel LayerNorm, so every
# channel's mean/var are local to its own flat HW block -- no cross-program
# reduction is needed.
#
# The platform rejects large grid sizes ("coreDim" > 65535), so a per-channel
# grid of N*C (=524288 here) cannot be launched.  We launch one program per
# sample (grid = N, small) and each program loops over that sample's C
# channels.  In the NCHW layout each channel is one contiguous HW block, so the
# per-channel HW vector stays contiguous across the loop (only the scalar
# channel base c*HW advances).
@triton.jit
def _groupnorm_loop_kernel(x_ptr, w_ptr, b_ptr, out_ptr,
                           C, HW, eps,
                           AFFINE: tl.constexpr, BLOCK: tl.constexpr):
    n = tl.program_id(0)
    base0 = n * C * HW

    offs = tl.arange(0, BLOCK)
    mask = offs < HW
    cnt = tl.sum(tl.where(mask, 1.0, 0.0))

    for c in tl.range(0, C):
        base = base0 + c * HW
        x = tl.load(x_ptr + base + offs, mask=mask, other=0.0)
        mean = tl.sum(x) / cnt
        dx = tl.where(mask, x - mean, 0.0)
        var = tl.sum(dx * dx) / cnt
        rstd = 1.0 / tl.sqrt(var + eps)
        y = (x - mean) * rstd
        if AFFINE:
            w = tl.load(w_ptr + c)
            b = tl.load(b_ptr + c)
            y = y * w + b
        tl.store(out_ptr + base + offs, y, mask=mask)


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
        HW = H * W
        BLOCK = max(triton.next_power_of_2(HW), 16)
        grid = (N,)

        _groupnorm_loop_kernel[grid](
            x,
            self.weight if self.affine else x,
            self.bias if self.affine else x,
            out, C, HW, self.eps,
            AFFINE=self.affine,
            BLOCK=BLOCK,
        )
        return out
