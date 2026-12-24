import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gn_fused_kernel(X, Y, S1, S2,
                     B, C, H, W, G, CPG,
                     eps,
                     NUM_PROGS,
                     BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    total = CPG * H * W

    # ---- Phase 1: cross-program reduction of sum(v) and sum(v^2) per (b,g) ----
    for it in tl.range(pid, B * G, NUM_PROGS):
        b = it // G
        g = it % G
        base = X + (b * C + g * CPG) * H * W
        s1 = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
        s2 = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
        for off in tl.range(0, total, BLOCK_SIZE):
            idx = off + tl.arange(0, BLOCK_SIZE)
            mask = idx < total
            x = tl.load(base + idx, mask=mask, other=0.0)
            v = tl.log(x + 1.0)
            s1 += v
            s2 += v * v
        tl.atomic_add(S1 + it, tl.sum(s1))
        tl.atomic_add(S2 + it, tl.sum(s2))

    # ---- Phase 2: normalize each (b,g) ----
    for it in tl.range(pid, B * G, NUM_PROGS):
        b = it // G
        g = it % G
        base = X + (b * C + g * CPG) * H * W
        ybase = Y + (b * C + g * CPG) * H * W
        mean = tl.load(S1 + it) / total
        var = tl.load(S2 + it) / total - mean * mean
        var = tl.maximum(var, 0.0)
        rstd = 1.0 / tl.sqrt(var + eps)
        for off in tl.range(0, total, BLOCK_SIZE):
            idx = off + tl.arange(0, BLOCK_SIZE)
            mask = idx < total
            x = tl.load(base + idx, mask=mask, other=0.0)
            v = tl.log(x + 1.0)
            y = (v - mean) * rstd
            tl.store(ybase + idx, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_groups, num_channels, eps):
        super().__init__()
        self.num_groups = num_groups
        self.num_channels = num_channels
        self.eps = eps

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        G = self.num_groups
        CPG = C // G
        eps = self.eps

        y = torch.empty_like(x)
        s1 = torch.zeros((B * G,), device=x.device, dtype=torch.float32)
        s2 = torch.zeros((B * G,), device=x.device, dtype=torch.float32)

        NUM_PROGS = 256
        BLOCK_SIZE = 1024
        _gn_fused_kernel[(NUM_PROGS,)](
            x, y, s1, s2,
            B, C, H, W, G, CPG,
            eps,
            NUM_PROGS,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return y
