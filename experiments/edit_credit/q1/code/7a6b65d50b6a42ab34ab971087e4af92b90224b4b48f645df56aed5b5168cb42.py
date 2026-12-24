import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_stack_kernel(
    X, W, B, Out,
    N, C, L, M, eps,
    AFFINE: tl.constexpr, BLOCK_L: tl.constexpr,
):
    c = tl.program_id(0)
    offs_l = tl.arange(0, BLOCK_L)
    mask = offs_l < L

    # pass 1: per-channel mean and (biased) variance over the (N, L) plane
    sumv = tl.zeros((BLOCK_L,), dtype=tl.float32)
    sumsq = tl.zeros((BLOCK_L,), dtype=tl.float32)
    for n in range(N):
        x = tl.load(X + (n * C + c) * L + offs_l, mask=mask, other=0.0).to(tl.float32)
        sumv += x
        sumsq += x * x
    s = tl.sum(sumv)
    sq = tl.sum(sumsq)
    mean = s / M
    var = (sq - s * mean) / M
    rstd = 1.0 / tl.sqrt(var + eps)

    if AFFINE:
        w = tl.load(W + c).to(tl.float32)
        b = tl.load(B + c).to(tl.float32)

    out_stride = N * C * L
    # pass 2: normalize and write both stacked copies to Out (2, N, C, L)
    for n in range(N):
        x = tl.load(X + (n * C + c) * L + offs_l, mask=mask, other=0.0).to(tl.float32)
        if AFFINE:
            y = (x - mean) * rstd * w + b
        else:
            y = (x - mean) * rstd
        dst = n * C * L + c * L + offs_l
        tl.store(Out + dst, y.to(Out.dtype.element_ty), mask=mask)
        tl.store(Out + out_stride + dst, y.to(Out.dtype.element_ty), mask=mask)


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
        out = torch.empty((2, N, C, L), device=dev, dtype=x.dtype)
        BLOCK_L = triton.next_power_of_2(L)
        w = self.weight if self.affine else out
        b = self.bias if self.affine else out
        _bn_stack_kernel[(C,)](
            x, w, b, out, N, C, L, M, self.eps,
            AFFINE=self.affine, BLOCK_L=BLOCK_L,
        )
        return out


def get_inputs():
    x = torch.randn(16, 64, 100)
    return [x]


def get_init_inputs():
    return [64]
