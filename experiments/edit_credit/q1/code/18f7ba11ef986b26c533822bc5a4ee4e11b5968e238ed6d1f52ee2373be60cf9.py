import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn1d_stack_fused(X, Out, W, B, RM, RV, eps, N, L, C: tl.constexpr,
                      BLOCK: tl.constexpr, AFFINE: tl.constexpr,
                      TRAIN: tl.constexpr):
    # one program per channel c ; channel c is independent so a single
    # program reduces over (n, l) then normalises + writes both stack halves.
    c = tl.program_id(0)
    CL = C * L

    if TRAIN:
        acc_s = 0.0
        acc_ss = 0.0
        for n in tl.range(N):
            base = n * CL + c * L
            for l0 in tl.range(0, L, BLOCK):
                offs = l0 + tl.arange(0, BLOCK)
                m = offs < L
                v = tl.load(X + base + offs, mask=m, other=0.0).to(tl.float32)
                acc_s += tl.sum(v)
                acc_ss += tl.sum(v * v)
        cnt = N * L
        mean = acc_s / cnt
        var = acc_ss / cnt - mean * mean
        rstd = 1.0 / tl.sqrt(var + eps)
    else:
        mean = tl.load(RM + c).to(tl.float32)
        var = tl.load(RV + c).to(tl.float32)
        rstd = 1.0 / tl.sqrt(var + eps)

    if AFFINE:
        w = tl.load(W + c).to(tl.float32)
        b = tl.load(B + c).to(tl.float32)
    else:
        w = 1.0
        b = 0.0

    half = N * C * L
    for n in tl.range(N):
        base = n * CL + c * L
        for l0 in tl.range(0, L, BLOCK):
            offs = l0 + tl.arange(0, BLOCK)
            m = offs < L
            v = tl.load(X + base + offs, mask=m, other=0.0).to(tl.float32)
            y = (v - mean) * rstd * w + b
            y = y.to(Out.dtype.element_ty)
            o = base + offs
            tl.store(Out + o, y, mask=m)
            tl.store(Out + half + o, y, mask=m)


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
        affine_ok = (self._affine and W is not None and B is not None)
        RM = bn.running_mean
        RV = bn.running_var

        out = torch.empty((2, N, C, L), device=dev, dtype=x.dtype)

        BLOCK = triton.next_power_of_2(L)
        w_arg = W if W is not None else x
        b_arg = B if B is not None else x
        rm_arg = RM if RM is not None else x
        rv_arg = RV if RV is not None else x
        _bn1d_stack_fused[(C,)](
            x, out, w_arg, b_arg, rm_arg, rv_arg, eps, N, L, C=C,
            BLOCK=BLOCK, AFFINE=affine_ok, TRAIN=train,
        )
        return out
