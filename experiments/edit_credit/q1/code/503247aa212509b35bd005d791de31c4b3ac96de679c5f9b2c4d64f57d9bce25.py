import torch
import triton
import triton.language as tl


@triton.jit
def _log_isnan_2d(X, OUT, xnum, xk, BM: tl.constexpr, BN: tl.constexpr):
    pid = tl.program_id(0)
    offs_m = pid * BM + tl.arange(0, BM)
    offs_n = tl.arange(0, BN)
    mask_m = offs_m < xnum
    mask = mask_m[:, None]
    pbase = tl.load(X + xk).to(tl.pointer_type(tl.float32))
    ptrs = pbase + offs_m[:, None] * xk + offs_n[None, :]
    x = tl.load(ptrs, mask=mask)
    lval = tl.log(x)
    bad = tl.math.isnan(lval)
    tl.store(OUT + offs_m[:, None] * xk + offs_n[None, :], bad, mask=mask)


@triton.jit
def _log_isnan_1d(X, OUT, n, BLK: tl.constexpr):
    base = tl.load(X).to(tl.pointer_type(tl.float32))
    start = tl.program_id(0) * BLK
    offs = start + tl.arange(0, BLK)
    mask = offs < n
    x = tl.load(base + offs, mask=mask)
    lval = tl.log(x)
    bad = tl.math.isnan(lval)
    tl.store(OUT + offs, bad, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_channels):
        super().__init__()
        self.input_channels = input_channels

    def forward(self, x):
        xf = x.float()
        ndim = xf.dim()
        if ndim == 0:
            n0 = 1
        elif ndim == 1:
            n0 = xf.numel()
        else:
            n0 = xf.shape[0]

        if ndim == 0:
            oshape = ()
        elif ndim == 1:
            oshape = (n0,)
        else:
            oshape = (n0, xf.shape[1])

        o = torch.empty(oshape, dtype=torch.bool, device=x.device)

        if xf.numel() == 0:
            return o

        if ndim == 0:
            X2 = xf.reshape(1, 1)
            O2 = o.reshape(1, 1)
            _log_isnan_2d[(1,)](X2, O2, 1, 1, BM=1, BN=1)
            return o

        if ndim == 1:
            K = 1
            BLK = 128
            while BLK < n0:
                BLK *= 2
            _log_isnan_1d[(triton.cdiv(n0, BLK),)](xf, o, n0, BLK=BLK)
            return o

        rows = n0
        cols = xf.shape[1]
        K = cols
        BM = 16
        BN = max(16, triton.next_power_of_2(cols))
        while BM * BN > 4096:
            BN //= 2
        _log_isnan_2d[(triton.cdiv(rows, BM),)](xf, o, rows, K, BM=BM, BN=BN)
        return o
