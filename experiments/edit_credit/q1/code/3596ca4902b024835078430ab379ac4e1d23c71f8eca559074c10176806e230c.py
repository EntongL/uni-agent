import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _global_powsum_kernel(X, PART, numel, p,
                          BLOCK_INNER: tl.constexpr):
    pid = tl.program_id(0)
    npg = tl.num_programs(0)
    offs_base = tl.arange(0, BLOCK_INNER)
    acc = tl.zeros((BLOCK_INNER,), dtype=tl.float32)
    chunk = (numel + npg - 1) // npg
    start = pid * chunk
    end = tl.minimum(start + chunk, numel)
    ii = 0
    while start + ii < end:
        idx = start + ii + offs_base
        msk = idx < end
        v = tl.load(X + idx, mask=msk, other=0.0)
        av = tl.abs(v) + 1e-30
        # |v|^p via exp(p*log(|v|)), fp32 portable
        pv = tl.exp(p * tl.log(av))
        pv = tl.where(msk, pv, 0.0)
        acc += pv
        ii += BLOCK_INNER
    r = tl.sum(acc)
    tl.store(PART + pid, r)


@triton.jit
def _finalize_kernel(X, W, B, OUT, inv_norm, shape1,
                     BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    msw = offs < shape1
    xptr = X + row * shape1 + offs
    xv = tl.load(xptr, mask=msw, other=0.0)
    wv = tl.load(W + offs, mask=msw, other=0.0)
    bv = tl.load(B + offs, mask=msw, other=0.0)
    xn = xv * inv_norm
    res = bv + xn * wv
    tl.store(OUT + row * shape1 + offs, res, mask=msw)


class ModelNew(nn.Module):
    def __init__(self, p):
        super().__init__()
        self.p = float(p)

    def forward(self, x, weight, bias):
        p = self.p
        shape = x.shape
        shape0 = int(shape[0])
        shape1 = int(shape[1])
        numel = int(x.numel())
        dev = x.device

        NUM_PROG = 256
        PART = torch.empty(NUM_PROG, device=dev, dtype=torch.float32)
        _global_powsum_kernel[(NUM_PROG,)](
            x, PART, numel, float(p),
            BLOCK_INNER=1024,
        )
        part_host = PART.detach().to("cpu", dtype=torch.float64)
        ssum = float(part_host.double().sum().item())
        if ssum < 0.0:
            ssum = 0.0
        norm = (ssum) ** (1.0 / p)
        eps = 1e-12
        if norm < eps:
            norm = eps
        inv_norm = 1.0 / norm

        out = torch.empty_like(x)
        _finalize_kernel[(shape0,)](
            x, weight, bias, out, float(inv_norm), shape1,
            BLOCK_N=triton.next_power_of_2(shape1),
        )
        return out
