import torch
import triton
import triton.language as tl


@triton.jit
def _addcmul_std_kernel(X, OUT, R, HW, S, TILE: tl.constexpr):
    pid = tl.program_id(0)
    nprogs = tl.num_programs(0)
    rinv = 1.0 / R.to(tl.float32)
    dminv = 1.0 / (R - 1).to(tl.float32)
    for start in range(pid, S, nprogs * TILE):
        offs = start + tl.arange(0, TILE)
        mask = offs < S
        x = tl.load(X + offs, mask=mask, other=0.0).to(tl.float32)
        stds = tl.zeros((TILE,), dtype=tl.float32)
        for i in range(R):
            xi = tl.load(X + (offs // HW) * HW + i * HW + (offs % HW), mask=mask, other=0.0).to(tl.float32)
            stds += xi * xi
        m2 = tl.sum(stds) * rinv
        x2 = tl.sum(x * x) * rinv
        var = (x2 - m2 * m2) * R * dminv
        std = tl.sqrt(var)
        out = std + std * x
        tl.store(OUT + offs, out, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, reduction_size):
        super().__init__()
        self.input_size = input_size
        self.reduction_size = reduction_size

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        R = x.shape[1]
        HW = H * W
        S = B * C * HW
        out = torch.empty_like(x)
        TILE = 256
        _addcmul_std_kernel[(256,)](x, out, R, HW, S, TILE=TILE)
        return out
