import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_fused_kernel(
    X,  # input [N, C, L] contiguous
    OUT,  # output [2, N, C, L]
    WEIGHT,  # [C]
    BIAS,  # [C]
    RUNNING_MEAN,  # [C]
    RUNNING_VAR,  # [C]
    N, C, L,
    eps, momentum,
    HAS_AFFINE: tl.constexpr,
    HAS_RUNNING: tl.constexpr,
    BLOCK_INNER: tl.constexpr,
):
    """Fused BatchNorm1d + stack kernel.
    Grid: (N, C). Each program handles one (n, c) pair.
    Two-pass: first reduce over L to get mean/var (but we need global over N*L).
    Actually for BN1d, normalization is over (N, L) for each channel c.
    We need a two-kernel approach or a single kernel with atomics.

    Alternative: use a 2D grid where one set of programs computes stats,
    another normalizes. But let's do it in one kernel with a different strategy:
    - Grid (C,) for stats computation is too slow for large N*L.

    Better: separate reduce and normalize kernels as before, but let me try
    a single-kernel approach where we launch (C,) programs, each reducing
    over all N*L elements for its channel, then normalizing all N*L elements.
    This works well when N*L is moderate.
    """
    pid_c = tl.program_id(0)

    total = N * L

    # Pass 1: compute sum and sumsq over all (n, l) for this channel
    s = 0.0
    sq = 0.0
    for start in tl.range(0, total, BLOCK_INNER):
        offs = start + tl.arange(0, BLOCK_INNER)
        mask = offs < total
        n_idx = offs // L
        l_idx = offs % L
        ptr = pid_c * L + n_idx * (C * L) + l_idx
        vals = tl.load(X + ptr, mask=mask, other=0.0)
        s += tl.sum(vals)
        sq += tl.sum(vals * vals)

    count = total.to(X.dtype.element_ty)
    mean = s / count
    var = sq / count - mean * mean
    inv_std = 1.0 / tl.sqrt(var + eps)

    if HAS_RUNNING:
        rm = tl.load(RUNNING_MEAN + pid_c)
        rv = tl.load(RUNNING_VAR + pid_c)
        new_rm = (1.0 - momentum) * rm + momentum * mean
        # Bessel's correction for unbiased variance
        new_rv = (1.0 - momentum) * rv + momentum * (total / (total - 1)) * var
        tl.store(RUNNING_MEAN + pid_c, new_rm)
        tl.store(RUNNING_VAR + pid_c, new_rv)

    if HAS_AFFINE:
        w = tl.load(WEIGHT + pid_c)
        b = tl.load(BIAS + pid_c)
    else:
        w = tl.full((1,), 1.0, dtype=X.dtype.element_ty)
        b = tl.full((1,), 0.0, dtype=X.dtype.element_ty)
        w = tl.sum(w)
        b = tl.sum(b)

    # Pass 2: normalize and write to both stacked outputs
    out_stride = N * C * L
    for start in tl.range(0, total, BLOCK_INNER):
        offs = start + tl.arange(0, BLOCK_INNER)
        mask = offs < total
        n_idx = offs // L
        l_idx = offs % L
        in_ptr = pid_c * L + n_idx * (C * L) + l_idx
        vals = tl.load(X + in_ptr, mask=mask, other=0.0)

        normed = (vals - mean) * inv_std * w + b

        # OUT[0, n, c, l] at offset n*C*L + c*L + l
        # OUT[1, n, c, l] at offset out_stride + n*C*L + c*L + l
        out_off = n_idx * (C * L) + pid_c * L + l_idx
        tl.store(OUT + out_off, normed, mask=mask)
        tl.store(OUT + out_off + out_stride, normed, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features: int, eps: float = 1e-05, momentum: float = 0.1,
                 affine: bool = True, track_running_stats: bool = True):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.momentum = momentum
        self.affine = affine
        self.track_running_stats = track_running_stats

        if affine:
            self.weight = nn.Parameter(torch.ones(num_features))
            self.bias = nn.Parameter(torch.zeros(num_features))
        else:
            self.register_parameter('weight', None)
            self.register_parameter('bias', None)

        if track_running_stats:
            self.register_buffer('running_mean', torch.zeros(num_features))
            self.register_buffer('running_var', torch.ones(num_features))
            self.register_buffer('num_batches_tracked', torch.tensor(0, dtype=torch.long))
        else:
            self.register_buffer('running_mean', None)
            self.register_buffer('running_var', None)
            self.register_buffer('num_batches_tracked', None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        N, C, L = x.shape
        device = x.device
        dtype = x.dtype

        out = torch.empty(2, N, C, L, device=device, dtype=dtype)

        BLOCK_INNER = 1024
        _bn_fused_kernel[(C,)](
            x, out,
            self.weight if self.affine else x,
            self.bias if self.affine else x,
            self.running_mean if self.track_running_stats else x,
            self.running_var if self.track_running_stats else x,
            N, C, L,
            self.eps, self.momentum,
            HAS_AFFINE=self.affine,
            HAS_RUNNING=self.track_running_stats,
            BLOCK_INNER=BLOCK_INNER,
        )

        return out
