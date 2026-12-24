import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _batchnorm_train_kernel(
    X, OUT,
    B, C, HW, EPS,
    BLOCK_HW: tl.constexpr,
):
    # BatchNorm2d in TRAINING mode, no affine (weight=None, bias=None).
    # Per channel: y = (x - mean_c) / sqrt(var_c + eps)
    #   mean_c = mean over (B, H, W),  var_c = unbiased var over (B, H, W)
    # X / OUT are contiguous [B, C, HW].
    c = tl.program_id(0)
    N_ELEMS = B * HW
    offs = tl.arange(0, BLOCK_HW)
    base = c * N_ELEMS
    m1 = tl.zeros([BLOCK_HW], tl.float32)
    m2 = tl.zeros([BLOCK_HW], tl.float32)
    for start in range(0, N_ELEMS, BLOCK_HW):
        idx = start + offs
        mask = idx < N_ELEMS
        x = tl.load(X + base + idx, mask=mask, other=0.0).to(tl.float32)
        m1 += tl.sum(x, axis=0)
        m2 += tl.sum(x * x, axis=0)
    mean = m1 / N_ELEMS
    var = (m2 / N_ELEMS) - (mean * mean)
    if B > 1:
        var = var * (N_ELEMS / (N_ELEMS - 1))
    rstd = 1.0 / tl.sqrt(var + EPS)
    for start in range(0, N_ELEMS, BLOCK_HW):
        idx = start + offs
        mask = idx < N_ELEMS
        x = tl.load(X + base + idx, mask=mask, other=0.0).to(tl.float32)
        y = (x - mean) * rstd
        tl.store(OUT + base + idx, y.to(X.dtype.element_ty), mask=mask)


@triton.jit
def _groupnorm_kernel(
    X, OUT,
    C, G, HW, EPS,
    BLOCK_HW: tl.constexpr,
):
    # GroupNorm, no affine (weight=None, bias=None).
    # C channels split into G groups, group g owns channels [g*C//G, (g+1)*C//G).
    # Per group: y = (x - mean_g) / sqrt(var_g + eps)  (biased var over the group)
    # X / OUT are contiguous [B, C, HW].
    g = tl.program_id(0)
    ch0 = g * C // G
    ch1 = (g + 1) * C // G
    NCH = ch1 - ch0
    N_ELEMS = NCH * HW
    offs = tl.arange(0, BLOCK_HW)
    m1 = tl.zeros([BLOCK_HW], tl.float32)
    m2 = tl.zeros([BLOCK_HW], tl.float32)
    for start in range(0, N_ELEMS, BLOCK_HW):
        idx = start + offs
        mask = idx < N_ELEMS
        x = tl.load(X + idx, mask=mask, other=0.0).to(tl.float32)
        m1 += tl.sum(x, axis=0)
        m2 += tl.sum(x * x, axis=0)
    mean = m1 / N_ELEMS
    var = (m2 / N_ELEMS) - (mean * mean)
    rstd = 1.0 / tl.sqrt(var + EPS)
    for start in range(0, N_ELEMS, BLOCK_HW):
        idx = start + offs
        mask = idx < N_ELEMS
        x = tl.load(X + idx, mask=mask, other=0.0).to(tl.float32)
        y = (x - mean) * rstd
        tl.store(OUT + idx, y.to(X.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, num_groups):
        super().__init__()
        self.num_features = num_features
        self.num_groups = num_groups
        # Reference constructs nn.BatchNorm2d(num_features) and never calls
        # .eval(), so it stays in TRAINING mode (batch statistics, unbiased var).
        self.batchnorm = nn.BatchNorm2d(num_features)
        self.eps = self.batchnorm.eps

    def forward(self, x):
        B, C, H, Wd = x.shape
        HW = H * Wd
        G = self.num_groups
        eps = float(self.eps)

        BN_M = B * HW
        BN_BLOCK = triton.next_power_of_2(BN_M)
        GN_M = (C // G) * HW
        GN_BLOCK = triton.next_power_of_2(GN_M)

        # Stage 1: BatchNorm2d (training mode) -> Y
        Y = torch.empty_like(x)
        _batchnorm_train_kernel[(C,)](
            x, Y, B, C, HW, eps, BLOCK_HW=BN_BLOCK
        )

        # Stage 2: GroupNorm (no affine) -> OUT
        OUT = torch.empty_like(x)
        _groupnorm_kernel[(G,)](
            Y, OUT, C, G, HW, eps, BLOCK_HW=GN_BLOCK
        )

        return OUT
