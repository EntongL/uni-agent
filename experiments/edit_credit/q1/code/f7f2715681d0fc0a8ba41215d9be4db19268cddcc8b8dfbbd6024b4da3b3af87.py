import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_stats_kernel(X, Mean, Rstd, eps, N, L, C: tl.constexpr,
                     BLOCK_L: tl.constexpr):
    # one program per channel c ; reduce over n in [0,N), l in [0,L)
    c = tl.program_id(0)
    acc_s = 0.0
    acc_ss = 0.0
    for n in tl.range(N):
        base = n * (C * L) + c * L
        for l0 in tl.range(0, L, BLOCK_L):
            offs = l0 + tl.arange(0, BLOCK_L)
            mask = offs < L
            v = tl.load(X + base + offs, mask=mask, other=0.0).to(tl.float32)
            acc_s += tl.sum(v)
            acc_ss += tl.sum(v * v)
    cnt = N * L
    mean = acc_s / cnt
    var = acc_ss / cnt - mean * mean
    rstd = 1.0 / tl.sqrt(var + eps)
    tl.store(Mean + c, mean)
    tl.store(Rstd + c, rstd)


@triton.jit
def _bn_apply_kernel(X, Out, Mean, Rstd, W, B, N, C, L, half,
                     BLOCK_L: tl.constexpr, AFFINE: tl.constexpr):
    # program grid (N*C) ; row id -> (n, c) ; handles l in [0,L) for that row
    pid = tl.program_id(0)
    n = pid // C
    c = pid - n * C
    base = n * (C * L) + c * L
    offs = tl.arange(0, BLOCK_L)
    mask = offs < L
    xv = tl.load(X + base + offs, mask=mask, other=0.0).to(tl.float32)
    mean = tl.load(Mean + c)
    rstd = tl.load(Rstd + c)
    if AFFINE:
        w = tl.load(W + c).to(tl.float32)
        b = tl.load(B + c).to(tl.float32)
    else:
        w = 1.0
        b = 0.0
    y = (xv - mean) * rstd * w + b
    y = y.to(Out.dtype.element_ty)
    o0 = n * (C * L) + c * L + offs
    tl.store(Out + o0, y, mask=mask)
    tl.store(Out + half + o0, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features: int, eps: float = 1e-05, momentum: float = 0.1,
                 affine: bool = True, track_running_stats: bool = True):
        super().__init__()
        self.batch_norm = nn.BatchNorm1d(
            num_features, eps=eps, momentum=momentum, affine=affine,
            track_running_stats=track_running_stats
        )
        self._eps = eps
        self._affine = affine

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bn = self.batch_norm
        x = x.contiguous()
        if x.dim() == 2:
            N, C = x.shape
            L = 1
        else:
            N, C, L = x.shape
        dev = x.device
        eps = float(self._eps)
        train = bool(bn.training)

        W = bn.weight if (self._affine and bn.weight is not None) else None
        B = bn.bias if (self._affine and bn.bias is not None) else None
        RM = bn.running_mean
        RV = bn.running_var
        affine_ok = (self._affine and W is not None and B is not None)

        mean = torch.empty((C,), device=dev, dtype=torch.float32)
        rstd = torch.empty((C,), device=dev, dtype=torch.float32)

        if train:
            BLOCK_L = max(16, triton.next_power_of_2(L))
            _bn_stats_kernel[(C,)](x, mean, rstd, eps, N, L, C=C, BLOCK_L=BLOCK_L)
        else:
            _bn_eval_stats[(C,)](RM, RV, mean, rstd, eps, C=C)

        out = torch.empty((2, N, C, L), device=dev, dtype=x.dtype)
        half = N * C * L
        BLOCK_L2 = max(16, triton.next_power_of_2(L))
        w_arg = W if W is not None else mean
        b_arg = B if B is not None else mean
        _bn_apply_kernel[(N * C,)](
            x, out, mean, rstd, w_arg, b_arg, N, C, L, half,
            BLOCK_L=BLOCK_L2, AFFINE=affine_ok,
        )
        return out


@triton.jit
def _bn_eval_stats(RM, RV, Mean, Rstd, eps, C: tl.constexpr):
    c = tl.program_id(0)
    mean = tl.load(RM + c).to(tl.float32)
    var = tl.load(RV + c).to(tl.float32)
    rstd = 1.0 / tl.sqrt(var + eps)
    tl.store(Mean + c, mean)
    tl.store(Rstd + c, rstd)
