import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gn_kernel(
    x_ptr, y_ptr,
    mean_ptr, rstd_ptr,
    w_ptr, b_ptr,
    HW, n_elem, cpg, eps,
    AFFINE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # Single fused kernel: one program per channel.
    # Phase 1: each program reduces its own channel (ReLU + sum, sumsq),
    #           accumulates into the group's atomic partial sums.
    # Phase 2: a grid-wide barrier (spin-wait on a counter) ensures all
    #           partial sums are visible before any program normalizes.
    # Phase 3: each program reads the finalized group mean/rstd and writes
    #           the normalized output for its channel.
    c = tl.program_id(0)
    g = c // cpg
    base = c.to(tl.int64) * HW
    offs = tl.arange(0, BLOCK)

    # ---- Phase 1: per-channel partial reduction ----
    s1 = tl.zeros([BLOCK], dtype=tl.float32)
    s2 = tl.zeros([BLOCK], dtype=tl.float32)
    for start in range(0, HW, BLOCK):
        idx = start + offs
        mask = idx < HW
        v = tl.load(x_ptr + base + idx, mask=mask, other=0.0).to(tl.float32)
        v = tl.maximum(v, 0.0)
        s1 += v
        s2 += v * v
    tl.atomic_add(mean_ptr + g, tl.sum(s1, axis=0))
    tl.atomic_add(rstd_ptr + g, tl.sum(s2, axis=0))

    # ---- Phase 2: grid-wide barrier ----
    tl.debug_barrier()
    nprog = tl.num_programs(0)
    tl.atomic_add(mean_ptr + nprog, 1.0)
    while tl.atomic_add(mean_ptr + nprog, 0.0) < nprog:
        pass
    tl.debug_barrier()

    # ---- Phase 3: finalize group stats + normalize ----
    if c == g * cpg:
        n = HW.to(tl.float32)
        m = tl.load(mean_ptr + g) / n
        v = tl.load(rstd_ptr + g) / n - m * m
        r = 1.0 / tl.sqrt(v + eps)
        tl.store(mean_ptr + g, m)
        tl.store(rstd_ptr + g, r)
        tl.store(mean_ptr + nprog, 0.0)

    mean = tl.load(mean_ptr + g)
    rstd = tl.load(rstd_ptr + g)
    if AFFINE:
        w = tl.load(w_ptr + c).to(tl.float32)
        b = tl.load(b_ptr + c).to(tl.float32)
    else:
        w = 1.0
        b = 0.0

    for start in range(0, HW, BLOCK):
        idx = start + offs
        mask = idx < HW
        v = tl.load(x_ptr + base + idx, mask=mask, other=0.0).to(tl.float32)
        v = tl.maximum(v, 0.0)
        y = (v - mean) * rstd * w + b
        tl.store(y_ptr + base + idx, y.to(x_ptr.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, num_groups, num_channels, eps, affine):
        super().__init__()
        self.num_groups = num_groups
        self.num_channels = num_channels
        self.in_channels = in_channels
        self.eps = eps
        self.affine = affine
        self.weight = nn.Parameter(torch.ones(num_channels))
        self.bias = nn.Parameter(torch.zeros(num_channels))

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        HW = H * W
        G = self.num_groups
        cpg = C // G
        y = torch.empty_like(x)
        # scratch: [G] partial-sum accumulators (sum, sumsq), +1 counter slot
        scratch = torch.zeros(G + 1, device=x.device, dtype=torch.float32)

        BLOCK = 1024
        _gn_kernel[(C,)](
            x, y, scratch, scratch,
            self.weight, self.bias,
            HW, B * C * HW, cpg, self.eps,
            AFFINE=self.affine,
            BLOCK=BLOCK,
            num_warps=8,
        )
        return y
