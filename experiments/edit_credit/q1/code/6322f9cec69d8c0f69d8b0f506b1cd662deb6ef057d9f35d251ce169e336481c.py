import torch
import triton
import triton.language as tl


@triton.jit
def _addcmul_std_kernel(X, OUT, R, HW, S, TILE: tl.constexpr):
    pid = tl.program_id(0)
    nprogs = tl.num_programs(0)
    for start in range(pid, S, nprogs * TILE):
        offs = start + tl.arange(0, TILE)
        mask = offs < S
        x = tl.load(X + offs, mask=mask, other=0.0).to(tl.float32)
        # Pass 1: mean of the R-channel row
        s1 = tl.zeros((TILE,), dtype=tl.float32)
        for i in range(R):
            s1 += tl.load(X + (offs // HW) * HW + i * HW + (offs % HW), mask=mask, other=0.0).to(tl.float32)
        mean = s1 / R.to(tl.float32)
        # Pass 2: sum of squared deviations -> Bessel variance
        s2 = tl.zeros((TILE,), dtype=tl.float32)
        for i in range(R):
            v = tl.load(X + (offs // HW) * HW + i * HW + (offs % HW), mask=mask, other=0.0).to(tl.float32)
            d = v - mean
            s2 += d * d
        var = s2 / (R - 1).to(tl.float32)
        std = tl.sqrt(var)
        tl.store(OUT + offs, std + std * x, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, reduction_size):
        super().__init__()
        self.input_size = input_size
        self.reduction_size = reduction_size

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        R = C
        HW = H * W
        S = B * C * HW
        out = torch.empty_like(x)
        TILE = 256
        _addcmul_std_kernel[(256,)](x, out, R, HW, S, TILE=TILE)
        return out
