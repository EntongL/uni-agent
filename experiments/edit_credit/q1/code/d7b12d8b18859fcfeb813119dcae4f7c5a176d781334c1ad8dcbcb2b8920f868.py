import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_mean_kernel(
    X, MEAN,
    N, C, L,
    BLOCK_NL: tl.constexpr,
):
    c = tl.program_id(0)
    base = c * L
    stride_n = C * L
    total = N * L
    sacc = tl.zeros((), dtype=tl.float32)
    for start in tl.range(0, total, BLOCK_NL):
        offs = start + tl.arange(0, BLOCK_NL)
        mask = offs < total
        n = offs // L
        l = offs % L
        ptr = base + n * stride_n + l
        x = tl.load(X + ptr, mask=mask, other=0.0).to(tl.float32)
        sacc += tl.sum(x)
    tl.store(MEAN + c, sacc / total)


@triton.jit
def _bn_cvar_kernel(
    X, MEAN, CVAR,
    N, C, L,
    BLOCK_NL: tl.constexpr,
):
    c = tl.program_id(0)
    base = c * L
    stride_n = C * L
    total = N * L
    m = tl.load(MEAN + c)
    acc = tl.zeros((), dtype=tl.float32)
    for start in tl.range(0, total, BLOCK_NL):
        offs = start + tl.arange(0, BLOCK_NL)
        mask = offs < total
        n = offs // L
        l = offs % L
        ptr = base + n * stride_n + l
        x = tl.load(X + ptr, mask=mask, other=0.0).to(tl.float32)
        d = x - m
        acc += tl.sum(d * d)
    # biased var (divide by numel); unbiased correction applied host-side
    tl.store(CVAR + c, acc / total)


@triton.jit
def _bn_norm_kernel(
    X, OUT,
    MEAN, RSTD,
    WEIGHT, BIAS,
    N, C, L,
    HAS_AFFINE: tl.constexpr,
    BLOCK_L: tl.constexpr,
):
    pid_nc = tl.program_id(0)
    pid_l = tl.program_id(1)
    n = pid_nc // C
    c = pid_nc % C
    stride_n = C * L
    base_in = n * stride_n + c * L
    l0 = pid_l * BLOCK_L
    offs_l = l0 + tl.arange(0, BLOCK_L)
    mask = offs_l < L
    x = tl.load(X + base_in + offs_l, mask=mask, other=0.0).to(tl.float32)
    mean = tl.load(MEAN + c)
    rstd = tl.load(RSTD + c)
    y = (x - mean) * rstd
    if HAS_AFFINE:
        w = tl.load(WEIGHT + c)
        b = tl.load(BIAS + c)
        y = y * w + b
    y = y.to(OUT.dtype.element_ty)
    plane = N * C * L
    out_off = n * stride_n + c * L + offs_l
    tl.store(OUT + out_off, y, mask=mask)
    tl.store(OUT + plane + out_off, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(
        self,
        num_features: int,
        eps: float = 1e-05,
        momentum: float = 0.1,
        affine: bool = True,
        track_running_stats: bool = True,
    ):
        super().__init__()
        self.batch_norm = nn.BatchNorm1d(
            num_features, eps=eps, momentum=momentum, affine=affine, track_running_stats=track_running_stats
        )
        self._eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bn = self.batch_norm
        x3 = x.contiguous()
        N, C, L = x3.shape
        eps = self._eps
        dev = x3.device

        training = bn.training
        track = bn.track_running_stats
        numel = N * L

        if training and track:
            BLOCK_NL = 256
            mean_b = torch.empty((C,), device=dev, dtype=torch.float32)
            cvar_b = torch.empty((C,), device=dev, dtype=torch.float32)
            _bn_mean_kernel[(C,)](x3, mean_b, N, C, L, BLOCK_NL=BLOCK_NL)
            _bn_cvar_kernel[(C,)](x3, mean_b, cvar_b, N, C, L, BLOCK_NL=BLOCK_NL)
            # cvar_b is biased var; convert to unbiased like torch
            var_b = cvar_b * (numel / (numel - 1))
            bn.running_mean.mul_(1.0 - bn.momentum).add_(bn.momentum * mean_b)
            bn.running_var.mul_(1.0 - bn.momentum).add_(bn.momentum * var_b)
            mean_use = mean_b
            rstd = 1.0 / torch.sqrt(var_b + eps)
        else:
            mean_use = bn.running_mean
            rstd = 1.0 / torch.sqrt(bn.running_var + eps)

        mean_c = mean_use.contiguous()
        rstd_c = rstd.contiguous()

        out = torch.empty((2, N, C, L), device=dev, dtype=x3.dtype)
        HAS_AFFINE = bn.affine
        BLOCK_L = 128
        nl_blocks = triton.cdiv(L, BLOCK_L)
        grid = (N * C, nl_blocks)
        _bn_norm_kernel[grid](
            x3, out, mean_c, rstd_c,
            bn.weight if HAS_AFFINE else out,
            bn.bias if HAS_AFFINE else out,
            N, C, L,
            HAS_AFFINE=HAS_AFFINE, BLOCK_L=BLOCK_L,
        )
        return out
