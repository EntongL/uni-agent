import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_mean_kernel(X, mean_ptr,
                    N, C, L,
                    BLOCK_L: tl.constexpr):
    c = tl.program_id(0)
    count = N * L
    acc_sum = tl.zeros((), dtype=X.dtype.element_ty)
    for n in range(N):
        offs_l = tl.arange(0, BLOCK_L)
        mask = offs_l < L
        ptrs = X + (n * (C * L)) + (c * L) + offs_l
        vals = tl.load(ptrs, mask=mask)
        acc_sum += tl.sum(vals)
    mean = acc_sum / count
    tl.store(mean_ptr + c, mean)


@triton.jit
def _bn_rstd_kernel(X, Mean, rstd_ptr,
                    N, C, L, EPS,
                    BLOCK_L: tl.constexpr):
    c = tl.program_id(0)
    count = N * L
    m = tl.load(Mean + c)
    acc_sq = tl.zeros((), dtype=X.dtype.element_ty)
    for n in range(N):
        offs_l = tl.arange(0, BLOCK_L)
        mask = offs_l < L
        ptrs = X + (n * (C * L)) + (c * L) + offs_l
        vals = tl.load(ptrs, mask=mask)
        d = vals - m
        acc_sq += tl.sum(d * d)
    # unbiased variance (count - 1 denominator) matching PyTorch train mode
    var = acc_sq / (count - 1)
    rstd = 1.0 / tl.sqrt(var + EPS)
    tl.store(rstd_ptr + c, rstd)


@triton.jit
def _bn_apply_kernel(X, Mean, Rstd, W, B, OUT,
                     N, C, L,
                     AFFINE: tl.constexpr,
                     BLOCK_L: tl.constexpr):
    # OUT shape (2, N, C, L); both halves identical
    n = tl.program_id(0)
    c = tl.program_id(1)
    offs_l = tl.arange(0, BLOCK_L)
    mask = offs_l < L
    in_off = (n * (C * L)) + (c * L) + offs_l
    x = tl.load(X + in_off, mask=mask)
    m = tl.load(Mean + c)
    r = tl.load(Rstd + c)
    norm = (x - m) * r
    if AFFINE:
        w = tl.load(W + c)
        b = tl.load(B + c)
        norm = norm * w + b
    plane = N * C * L
    out_off = (n * (C * L)) + (c * L) + offs_l
    tl.store(OUT + out_off, norm, mask=mask)
    tl.store(OUT + plane + out_off, norm, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps=1e-05, momentum=0.1,
                 affine=True, track_running_stats=True):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.affine = affine
        if affine:
            self.weight = nn.Parameter(torch.ones(num_features))
            self.bias = nn.Parameter(torch.zeros(num_features))
        else:
            self.register_parameter('weight', None)
            self.register_parameter('bias', None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        N, C, L = x.shape
        x = x.contiguous()
        dev = x.device
        mean = torch.empty(C, device=dev, dtype=x.dtype)
        rstd = torch.empty(C, device=dev, dtype=x.dtype)
        BLOCK_L = max(triton.next_power_of_2(L), 16)
        _bn_mean_kernel[(C,)](x, mean, N, C, L, BLOCK_L=BLOCK_L)
        _bn_rstd_kernel[(C,)](x, mean, rstd, N, C, L, self.eps, BLOCK_L=BLOCK_L)
        out = torch.empty((2, N, C, L), device=dev, dtype=x.dtype)
        grid = (N, C)
        if self.affine:
            w = self.weight.contiguous()
            b = self.bias.contiguous()
            _bn_apply_kernel[grid](x, mean, rstd, w, b, out, N, C, L,
                                   AFFINE=True, BLOCK_L=BLOCK_L)
        else:
            one = torch.ones(1, device=dev, dtype=x.dtype)
            zero = torch.zeros(1, device=dev, dtype=x.dtype)
            _bn_apply_kernel[grid](x, mean, rstd, one, zero, out, N, C, L,
                                   AFFINE=False, BLOCK_L=BLOCK_L)
        return out
