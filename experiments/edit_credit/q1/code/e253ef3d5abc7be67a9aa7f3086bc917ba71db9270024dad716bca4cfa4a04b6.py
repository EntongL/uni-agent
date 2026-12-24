import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_stats_kernel(X, Mean, Rstd, RM, RV, eps, N, L, C: tl.constexpr,
                     BLOCK_L: tl.constexpr, TRAIN: tl.constexpr):
    # one program per channel c ; reduce over n in [0,N), l in [0,L)
    c = tl.program_id(0)
    if TRAIN:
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
    else:
        mean = tl.load(RM + c)
        var = tl.load(RV + c)
        rstd = 1.0 / tl.sqrt(var + eps)
        tl.store(Mean + c, mean)
        tl.store(Rstd + c, rstd)


@triton.jit
def _bn_apply_kernel(X, Out, Mean, Rstd, W, B, C, L, total, half,
                     BLOCK_SIZE: tl.constexpr, AFFINE: tl.constexpr,
                     NUM_PROG: tl.constexpr):
    # elementwise over flat (N*C*L); store into both stack halves
    start = tl.program_id(0) * BLOCK_SIZE
    stride = NUM_PROG * BLOCK_SIZE
    for i in tl.range(start, total, stride):
        offs = i + tl.arange(0, BLOCK_SIZE)
        mask = offs < total
        xv = tl.load(X + offs, mask=mask, other=0.0).to(tl.float32)
        # flat index offs = n*(C*L) + c*L + l ; recover c
        cl = C * L
        rem = offs - (offs // cl) * cl          # = c*L + l
        c = rem // L
        mean = tl.load(Mean + c, mask=mask, other=0.0)
        rstd = tl.load(Rstd + c, mask=mask, other=0.0)
        if AFFINE:
            w = tl.load(W + c, mask=mask, other=1.0).to(tl.float32)
            b = tl.load(B + c, mask=mask, other=0.0).to(tl.float32)
        else:
            w = tl.full((BLOCK_SIZE,), 1.0, dtype=tl.float32)
            b = tl.full((BLOCK_SIZE,), 0.0, dtype=tl.float32)
        y = (xv - mean) * rstd * w + b
        y = y.to(Out.dtype.element_ty)
        tl.store(Out + offs, y, mask=mask)
        tl.store(Out + half + offs, y, mask=mask)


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
        total = N * C * L
        half = total
        train = bn.training and bn.track_running_stats

        dev = x.device
        mean = torch.empty((C,), device=dev, dtype=torch.float32)
        rstd = torch.empty((C,), device=dev, dtype=torch.float32)

        eps = float(self._eps)
        W = bn.weight if (self._affine and bn.weight is not None) else None
        B = bn.bias if (self._affine and bn.bias is not None) else None
        RM = bn.running_mean
        RV = bn.running_var
        have_running = (RM is not None) and (RV is not None)
        use_train = train and not (bn.track_running_stats and False)  # train path uses batch stats

        # stats kernel: grid over C
        BLOCK_L = 128
        _bn_stats_kernel[(C,)](
            x, mean, rstd,
            (RM if have_running else mean), (RV if have_running else mean),
            eps, N, L, C=C, BLOCK_L=BLOCK_L, TRAIN=train,
        )

        # output (2, N, C, L)
        out = torch.empty((2, N, C, L), device=dev, dtype=x.dtype)

        # apply kernel: fixed 256 programs, grid-stride
        NUM_PROG = 256
        BLOCK_SIZE = 256
        affine_ok = (self._affine and W is not None and B is not None)
        _bn_apply_kernel[(NUM_PROG,)](
            x, out, mean, rstd,
            (W if W is not None else mean), (B if B is not None else mean),
            C, L, total, half,
            BLOCK_SIZE=BLOCK_SIZE, AFFINE=affine_ok,
            NUM_PROG=NUM_PROG,
        )
        return out
