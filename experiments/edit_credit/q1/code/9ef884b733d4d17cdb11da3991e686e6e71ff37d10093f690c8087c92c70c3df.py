import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_reduce_kernel(
    X_ptr,
    SUM_ptr,
    SUMSQ_ptr,
    NL,  # N * L (elements per channel)
    C,   # number of channels
    BLOCK_SIZE: tl.constexpr,
):
    """For each channel c, reduce over N*L elements to get sum and sum_sq."""
    c = tl.program_id(0)
    base = c * NL
    total_sum = tl.zeros((), dtype=tl.float32)
    total_sumsq = tl.zeros((), dtype=tl.float32)
    for start in range(0, NL, BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < NL
        x = tl.load(X_ptr + base + offs, mask=mask, other=0.0)
        total_sum += tl.sum(x)
        total_sumsq += tl.sum(x * x)
    tl.store(SUM_ptr + c, total_sum)
    tl.store(SUMSQ_ptr + c, total_sumsq)


@triton.jit
def _bn_normalize_stack_kernel(
    X_ptr,
    SUM_ptr,
    SUMSQ_ptr,
    W_ptr,
    B_ptr,
    OUT_ptr,
    NL,       # N * L
    C,        # channels
    N,        # batch size
    eps,
    BLOCK_SIZE: tl.constexpr,
):
    """Normalize each element and write to both halves of stacked output."""
    # Each program handles a tile of elements within one channel
    pid_c = tl.program_id(0)
    pid_t = tl.program_id(1)  # tile index along N*L

    c = pid_c
    base_off = c * NL
    tile_start = pid_t * BLOCK_SIZE
    offs = tile_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < NL

    x = tl.load(X_ptr + base_off + offs, mask=mask, other=0.0)

    total_sum = tl.load(SUM_ptr + c)
    total_sumsq = tl.load(SUMSQ_ptr + c)

    mean = total_sum / NL
    var = total_sumsq / NL - mean * mean
    rstd = 1.0 / tl.sqrt(var + eps)

    w = tl.load(W_ptr + c, mask=mask, other=1.0)
    b = tl.load(B_ptr + c, mask=mask, other=0.0)

    y = (x - mean) * rstd * w + b

    # Decompose linear index offs (in [0, NL)) into (n, l)
    # Layout: x[n, c, l] with strides (C*L, L, 1)
    # linear index within channel: idx = n * L + l
    L = NL // N
    n_idx = offs // L
    l_idx = offs % L

    # Output layout: out[n_out, c, l] with shape (2*N, C, L)
    # out stride: (C*L, L, 1)
    # For first copy: n_out = n_idx
    # For second copy: n_out = n_idx + N
    # out_flat = n_out * (C*L) + c * L + l
    #          = n_out * (NL) + c * L + l  ... wait no
    # C*L = C * L, and NL = N * L
    # out_flat = n_out * C * L + c * L + l

    CL = C * L
    out_off1 = n_idx * CL + c * L + l_idx
    out_off2 = (n_idx + N) * CL + c * L + l_idx

    tl.store(OUT_ptr + out_off1, y, mask=mask)
    tl.store(OUT_ptr + out_off2, y, mask=mask)


@triton.jit
def _bn_running_stats_kernel(
    SUM_ptr,
    SUMSQ_ptr,
    RM_ptr,
    RV_ptr,
    NL,
    momentum,
    C,
):
    """Update running mean and running var (unbiased)."""
    c = tl.program_id(0)
    total_sum = tl.load(SUM_ptr + c)
    total_sumsq = tl.load(SUMSQ_ptr + c)

    mean = total_sum / NL
    # biased var
    var_biased = total_sumsq / NL - mean * mean
    # unbiased var: Bessel correction
    if NL > 1:
        var_unbiased = var_biased * NL / (NL - 1)
    else:
        var_unbiased = var_biased

    rm = tl.load(RM_ptr + c)
    rv = tl.load(RV_ptr + c)

    new_rm = (1.0 - momentum) * rm + momentum * mean
    new_rv = (1.0 - momentum) * rv + momentum * var_unbiased

    tl.store(RM_ptr + c, new_rm)
    tl.store(RV_ptr + c, new_rv)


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
        self.num_features = num_features
        self.eps = eps
        self.momentum = momentum
        self.affine = affine
        self.track_running_stats = track_running_stats

        # Register buffers matching PyTorch BN semantics
        self.register_buffer('running_mean', torch.zeros(num_features))
        self.register_buffer('running_var', torch.ones(num_features))
        if affine:
            self.register_parameter('weight', torch.nn.Parameter(torch.ones(num_features)))
            self.register_parameter('bias', torch.nn.Parameter(torch.zeros(num_features)))
        else:
            self.register_parameter('weight', None)
            self.register_parameter('bias', None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: (N, C, L)
        N, C, L = x.shape
        NL = N * L
        device = x.device
        dtype = x.dtype

        # Ensure contiguous
        x = x.contiguous()

        # Allocate reduction buffers
        sum_buf = torch.empty(C, device=device, dtype=torch.float32)
        sumsq_buf = torch.empty(C, device=device, dtype=torch.float32)

        # Kernel 1: reduce per channel
        BLOCK_REDUCE = 1024
        _bn_reduce_kernel[(C,)](
            x, sum_buf, sumsq_buf,
            NL, C,
            BLOCK_SIZE=BLOCK_REDUCE,
        )

        # Output: stacked shape (2*N, C, L)
        out = torch.empty(2 * N, C, L, device=device, dtype=dtype)

        # Kernel 2: normalize and write to both halves
        BLOCK_NORM = 256
        num_tiles = triton.cdiv(NL, BLOCK_NORM)
        # Handle affine
        if self.affine:
            w = self.weight.float()
            b = self.bias.float()
        else:
            w = torch.ones(C, device=device, dtype=torch.float32)
            b = torch.zeros(C, device=device, dtype=torch.float32)

        _bn_normalize_stack_kernel[(C, num_tiles)](
            x, sum_buf, sumsq_buf,
            w, b,
            out,
            NL, C, N,
            self.eps,
            BLOCK_SIZE=BLOCK_NORM,
        )

        # Kernel 3: update running stats
        if self.track_running_stats and self.training:
            _bn_running_stats_kernel[(C,)](
                sum_buf, sumsq_buf,
                self.running_mean, self.running_var,
                NL, self.momentum, C,
            )

        return out
