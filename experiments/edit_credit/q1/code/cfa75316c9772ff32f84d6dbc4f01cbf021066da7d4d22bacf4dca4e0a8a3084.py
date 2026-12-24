import torch
import torch.nn as nn
import triton
import triton.language as tl


# GroupNorm with num_groups == num_channels == C is per-channel LayerNorm.
# Kernel: grid = (N,); each program handles one sample and loops over all C
# channels. For contiguous NCHW the HW block is contiguous, so the HW vector
# index stays contiguous per channel (only the scalar channel base advances).
# coreDim = grid size = N (well under 65535); the C channels are tiled by
# looping inside the program.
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

        # Per-sample program loops over all C channels. Pick parallelism so the
        # channel loop is resident and does not oversubscribe the cores (avoid
        # OOM/timeout on the 512x1024x28x28 case).
        if C <= 16:
            nw = 1
        elif C <= 64:
            nw = 2
        elif C <= 256:
            nw = 4
        else:
            nw = 8
        ns = 2 if BLOCK <= 1024 else 1

        _groupnorm_loop_kernel[grid](
            x,
            self.weight if self.affine else x,
            self.bias if self.affine else x,
            out, C, HW, self.eps,
            AFFINE=self.affine,
            BLOCK=BLOCK,
            num_warps=nw,
            num_stages=ns,
        )
        return out
