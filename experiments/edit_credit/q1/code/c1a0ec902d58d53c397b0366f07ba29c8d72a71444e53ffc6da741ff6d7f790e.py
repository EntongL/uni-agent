import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_reduce_kernel(
    X,                       # (N, C, L) contiguous-ish, we index manually
    SUM,                     # (C,) out
    SUMSQ,                   # (C,) out
    N, C, L,
    BLOCK_NL: tl.constexpr,
):
    c = tl.program_id(0)
    base = c * L  # offset for channel c, element (n,l) is n*C*L + c*L + l
    stride_n = C * L

    total = N * L
    s = tl.zeros((BLOCK_NL,), dtype=X.dtype.element_ty)
    sq = tl.zeros((BLOCK_NL,), dtype=X.dtype.element_ty)

    # accumulate in float32
    sacc = tl.zeros((), dtype=tl.float32)
    sqacc = tl.zeros((), dtype=tl.float32)

    for start in tl.range(0, total, BLOCK_NL):
        offs = start + tl.arange(0, BLOCK_NL)
        mask = offs < total
        # decompose flat index (n*l + l) into n and l
        n = offs // L
        l = offs % L
        ptr = base + n * stride_n + l
        x = tl.load(X + ptr, mask=mask, other=0.0).to(tl.float32)
        sacc += tl.sum(x)
        sqacc += tl.sum(x * x)

    tl.store(SUM + c, sacc)
    tl.store(SUMSQ + c, sqacc)


@triton.jit
def _bn_norm_kernel(
    X,                       # (N, C, L)
    OUT,                     # (2, N, C, L)
    MEAN,                    # (C,)
    RSTD,                    # (C,)
    WEIGHT,                  # (C,) or None (use 1)
    BIAS,                    # (C,) or None (use 0)
    N, C, L,
    HAS_AFFINE: tl.constexpr,
    BLOCK_L: tl.constexpr,
):
    # grid: (N*C, num_l_blocks)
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

    # OUT layout (2, N, C, L): out[k, n, c, l]
    # offset = k*(N*C*L) + n*C*L + c*L + l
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

        if training and track:
            # compute batch stats in triton, then update running stats in torch (deterministic small ops)
            NUMB = 256
            BLOCK_NL = 256
            sum_buf = torch.empty((C,), device=dev, dtype=torch.float32)
            sumsq_buf = torch.empty((C,), device=dev, dtype=torch.float32)
            _bn_reduce_kernel[(C,)](
                x3, sum_buf, sumsq_buf, N, C, L, BLOCK_NL=BLOCK_NL,
            )
            numel = N * L
            mean_b = sum_buf / numel
            # unbiased var like torch: E[x^2] - mean^2 with correction
            var_b = (sumsq_buf / numel) - mean_b * mean_b
            # torch uses unbiased: multiply by numel/(numel-1)
            var_b = var_b * (numel / (numel - 1))
            # running stats update (torch formula): rm = (1-m)*rm + m*mean
            bn.running_mean.mul_(1.0 - bn.momentum).add_(bn.momentum * mean_b)
            bn.running_var.mul_(1.0 - bn.momentum).add_(bn.momentum * var_b)
            mean_use = mean_b
            invstd = 1.0 / torch.sqrt(var_b + eps)
        else:
            mean_use = bn.running_mean
            invstd = 1.0 / torch.sqrt(bn.running_var + eps)

        mean_c = mean_use.contiguous()
        invstd_c = invstd.contiguous()

        out = torch.empty((2, N, C, L), device=dev, dtype=x3.dtype)

        HAS_AFFINE = bn.affine
        BLOCK_L = 128
        nl_blocks = triton.cdiv(L, BLOCK_L)
        grid = (N * C, nl_blocks)
        _bn_norm_kernel[grid](
            x3, out, mean_c, invstd_c,
            bn.weight if HAS_AFFINE else out,
            bn.bias if HAS_AFFINE else out,
            N, C, L,
            HAS_AFFINE=HAS_AFFINE, BLOCK_L=BLOCK_L,
        )
        return out
