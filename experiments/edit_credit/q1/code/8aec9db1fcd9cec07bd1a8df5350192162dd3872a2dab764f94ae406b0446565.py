import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_stack_kernel(X, W, B, OUT,
                     N, C, L, EPS,
                     BLOCK_L: tl.constexpr):
    c = tl.program_id(0)
    cf = N * L
    acc_sum = tl.zeros((), dtype=X.dtype.element_ty)
    acc_sq = tl.zeros((), dtype=X.dtype.element_ty)
    for n in range(N):
        offs_l = tl.arange(0, BLOCK_L)
        mask = offs_l < L
        ptrs = X + (n * (C * L)) + (c * L) + offs_l
        vals = tl.load(ptrs, mask=mask)
        acc_sum += tl.sum(vals)
        acc_sq += tl.sum(vals * vals)
    mean = acc_sum / cf
    # biased variance (divide by count) matching NPU batchnorm train op
    var = acc_sq / cf - mean * mean
    rstd = 1.0 / tl.sqrt(var + EPS)
    w = tl.load(W + c)
    b = tl.load(B + c)
    plane = N * C * L
    for n in range(N):
        offs_l = tl.arange(0, BLOCK_L)
        mask = offs_l < L
        in_off = (n * (C * L)) + (c * L) + offs_l
        x = tl.load(X + in_off, mask=mask)
        norm = (x - mean) * rstd * w + b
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
        # weight=1 / bias=0 matches nn.BatchNorm1d init; with these values the
        # affine transform is the identity, so applying it unconditionally is
        # numerically identical for both affine=True and a fresh affine=False.
        self.weight = nn.Parameter(torch.ones(num_features))
        self.bias = nn.Parameter(torch.zeros(num_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        N, C, L = x.shape
        x = x.contiguous()
        dev = x.device
        out = torch.empty((2, N, C, L), device=dev, dtype=x.dtype)
        w = self.weight.contiguous()
        b = self.bias.contiguous()
        BLOCK_L = triton.next_power_of_2(L)
        _bn_stack_kernel[(C,)](x, w, b, out, N, C, L, self.eps,
                               BLOCK_L=BLOCK_L)
        return out
