import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_reduce_kernel(
    X,  # pointer to input [N, C, L]
    SUM,  # output pointer for sums [C]
    SUMSQ,  # output pointer for sum of squares [C]
    N, C, L,
    BLOCK_SIZE: tl.constexpr,
):
    """Compute per-channel sum and sum-of-squares over N*L elements."""
    pid_c = tl.program_id(0)

    # Each program handles one channel, loops over all N*L elements
    total = N * L
    base = pid_c * L  # channel stride: x[n, c, l] = x[n*C*L + c*L + l]

    s = tl.zeros((BLOCK_SIZE,), dtype=X.dtype.element_ty)
    sq = tl.zeros((BLOCK_SIZE,), dtype=X.dtype.element_ty)

    for start in tl.range(0, total, BLOCK_SIZE):
        # We need to map linear index into (n, l) space
        # linear_idx = n * L + l
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < total
        n_idx = offs // L
        l_idx = offs % L
        # x[n, c, l] is at offset n*C*L + c*L + l
        ptr = base + n_idx * (C * L) + l_idx
        vals = tl.load(X + ptr, mask=mask, other=0.0)
        s += vals
        sq += vals * vals

    # Reduce within block
    s_val = tl.sum(s)
    sq_val = tl.sum(sq)

    tl.store(SUM + pid_c, s_val)
    tl.store(SUMSQ + pid_c, sq_val)


@triton.jit
def _bn_normalize_stack_kernel(
    X,  # input [N, C, L]
    SUM,  # [C]
    SUMSQ,  # [C]
    WEIGHT,  # [C] or None
    BIAS,  # [C] or None
    OUT,  # output [2, N, C, L]
    RUNNING_MEAN,  # [C]
    RUNNING_VAR,  # [C]
    N, C, L,
    eps, momentum,
    HAS_AFFINE: tl.constexpr,
    HAS_RUNNING: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """Normalize per-channel and write stacked output [2, N, C, L]."""
    pid_n = tl.program_id(0)
    pid_c = tl.program_id(1)

    total_l = L
    sum_c = tl.load(SUM + pid_c)
    sumsq_c = tl.load(SUMSQ + pid_c)

    count = N * L
    mean = sum_c / count
    var = sumsq_c / count - mean * mean

    inv_std = 1.0 / tl.sqrt(var + eps)

    # Update running stats
    if HAS_RUNNING:
        rm = tl.load(RUNNING_MEAN + pid_c)
        rv = tl.load(RUNNING_VAR + pid_c)
        new_rm = (1.0 - momentum) * rm + momentum * mean
        new_rv = (1.0 - momentum) * rv + momentum * (count / (count - 1.0)) * var
        tl.store(RUNNING_MEAN + pid_c, new_rm)
        tl.store(RUNNING_VAR + pid_c, new_rv)

    if HAS_AFFINE:
        w = tl.load(WEIGHT + pid_c)
        b = tl.load(BIAS + pid_c)
    else:
        w = 1.0
        b = 0.0

    # Loop over L dimension for this (n, c)
    for l_start in tl.range(0, total_l, BLOCK_SIZE):
        l_offs = l_start + tl.arange(0, BLOCK_SIZE)
        mask = l_offs < total_l

        # Load x[n, c, l]
        x_ptr = pid_n * (C * L) + pid_c * L + l_offs
        vals = tl.load(X + x_ptr, mask=mask, other=0.0)

        # Normalize
        normed = (vals - mean) * inv_std
        if HAS_AFFINE:
            normed = normed * w + b

        # Store to both halves of stacked output: OUT[0, n, c, l] and OUT[1, n, c, l]
        # OUT shape [2, N, C, L], so OUT[i, n, c, l] = OUT[i*N*C*L + n*C*L + c*L + l]
        out_base = pid_n * (C * L) + pid_c * L + l_offs
        out_stride = N * C * L

        tl.store(OUT + out_base, normed, mask=mask)
        tl.store(OUT + out_base + out_stride, normed, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features: int, eps: float = 1e-05, momentum: float = 0.1,
                 affine: bool = True, track_running_stats: bool = True):
        super().__init__()
        self.batch_norm = nn.BatchNorm1d(
            num_features, eps=eps, momentum=momentum, affine=affine,
            track_running_stats=track_running_stats
        )
        self.num_features = num_features
        self.eps = eps
        self.momentum = momentum
        self.affine = affine
        self.track_running_stats = track_running_stats

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        N, C, L = x.shape
        device = x.device
        dtype = x.dtype

        # Allocate reduction buffers
        sum_buf = torch.empty(C, device=device, dtype=dtype)
        sumsq_buf = torch.empty(C, device=device, dtype=dtype)

        # Step 1: Reduce to get per-channel sum and sumsq
        BLOCK_REDUCE = 1024
        _bn_reduce_kernel[(C,)](
            x, sum_buf, sumsq_buf,
            N, C, L,
            BLOCK_SIZE=BLOCK_REDUCE,
        )

        # Allocate output [2, N, C, L]
        out = torch.empty(2, N, C, L, device=device, dtype=dtype)

        # Step 2: Normalize and stack
        BLOCK_NORM = 256
        grid = (N, C)
        _bn_normalize_stack_kernel[grid](
            x, sum_buf, sumsq_buf,
            self.batch_norm.weight if self.affine else x,
            self.batch_norm.bias if self.affine else x,
            out,
            self.batch_norm.running_mean,
            self.batch_norm.running_var,
            N, C, L,
            self.eps, self.momentum,
            HAS_AFFINE=self.affine,
            HAS_RUNNING=self.track_running_stats,
            BLOCK_SIZE=BLOCK_NORM,
        )

        return out
