import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_stats_kernel(X, Mean, Var, N, C, L, M, BLOCK_L: tl.constexpr):
    c = tl.program_id(0)
    offs_l = tl.arange(0, BLOCK_L)
    mask = offs_l < L
    # pass 1: mean
    sumv = tl.zeros((BLOCK_L,), dtype=tl.float32)
    for n in range(N):
        ptrs = X + (n * C + c) * L + offs_l
        x = tl.load(ptrs, mask=mask, other=0.0).to(tl.float32)
        sumv += x
    mean = tl.sum(sumv) / M
    # pass 2: centered second moment (stable unbiased variance)
    sumc = tl.zeros((BLOCK_L,), dtype=tl.float32)
    for n in range(N):
        ptrs = X + (n * C + c) * L + offs_l
        x = tl.load(ptrs, mask=mask, other=0.0).to(tl.float32)
        d = x - mean
        sumc += d * d
    var = tl.sum(sumc) / (M - 1)
    tl.store(Mean + c, mean)
    tl.store(Var + c, var)


@triton.jit
def _bn_apply_stack_kernel(
    X, Mean, Var, W, B, Out,
    N, C, L, eps,
    AFFINE: tl.constexpr, BLOCK_L: tl.constexpr,
):
    pid_n = tl.program_id(0)
    c = tl.program_id(1)
    offs_l = tl.arange(0, BLOCK_L)
    mask = offs_l < L

    base = (pid_n * C + c) * L + offs_l
    x = tl.load(X + base, mask=mask, other=0.0).to(tl.float32)

    mean = tl.load(Mean + c)
    var = tl.load(Var + c)
    rstd = 1.0 / tl.sqrt(var + eps)

    if AFFINE:
        w = tl.load(W + c).to(tl.float32)
        b = tl.load(B + c).to(tl.float32)
        y = (x - mean) * rstd * w + b
    else:
        y = (x - mean) * rstd

    # Out shape (2, N, C, L); write both stacked copies.
    out_stride_ncl = N * C * L
    dst = pid_n * C * L + c * L + offs_l
    tl.store(Out + 0 * out_stride_ncl + dst, y.to(Out.dtype.element_ty), mask=mask)
    tl.store(Out + 1 * out_stride_ncl + dst, y.to(Out.dtype.element_ty), mask=mask)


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
        if affine:
            self.weight = nn.Parameter(torch.ones(num_features))
            self.bias = nn.Parameter(torch.zeros(num_features))
        if track_running_stats:
            self.register_buffer("running_mean", torch.zeros(num_features))
            self.register_buffer("running_var", torch.ones(num_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        N, C, L = x.shape
        M = N * L

        dev = x.device
        Mean = torch.empty((C,), device=dev, dtype=torch.float32)
        Var = torch.empty((C,), device=dev, dtype=torch.float32)

        BLOCK_L = triton.next_power_of_2(max(1, L))
        _bn_stats_kernel[(C,)](x, Mean, Var, N, C, L, M, BLOCK_L=BLOCK_L)

        out = torch.empty((2, N, C, L), device=dev, dtype=x.dtype)
        _bn_apply_stack_kernel[(N, C)](
            x, Mean, Var,
            (self.weight if self.affine else Mean),
            (self.bias if self.affine else Mean),
            out,
            N, C, L, self.eps,
            AFFINE=self.affine, BLOCK_L=BLOCK_L,
        )
        return out


def get_inputs():
    x = torch.randn(16, 64, 100)
    return [x]


def get_init_inputs():
    return [64]
