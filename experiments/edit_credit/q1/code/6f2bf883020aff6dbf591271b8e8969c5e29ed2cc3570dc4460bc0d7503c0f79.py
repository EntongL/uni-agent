import torch
import triton
import triton.language as tl


@triton.jit
def _std_div_kernel(
    x_ptr, out_ptr,
    N, M, K,
    UNBIASED: tl.constexpr,
    NBLK: tl.constexpr,
):
    cn = tl.arange(0, NBLK)
    ccm = cn < N
    nf = N.to(tl.float32)
    s0 = tl.zeros((NBLK,), dtype=tl.float32)
    q0 = tl.zeros((NBLK,), dtype=tl.float32)
    s1 = tl.zeros((NBLK,), dtype=tl.float32)
    q1 = tl.zeros((NBLK,), dtype=tl.float32)
    k0 = 0
    for k in tl.range(0, K):
        a0 = k0 * N + cn
        m0 = (k0 < M) & ccm
        x0 = tl.load(x_ptr + a0, mask=m0, other=0.0).to(tl.float32)
        s0 += x0
        q0 += x0 * x0
        a1 = (k0 + 1) * N + cn
        m1 = (k0 + 1 < M) & ccm
        x1 = tl.load(x_ptr + a1, mask=m1, other=0.0).to(tl.float32)
        s1 += x1
        q1 += x1 * x1
        k0 += 2
    csum = s0 + s1
    cq = q0 + q1
    mean = csum / nf
    var = cq / nf - mean * mean
    var = tl.maximum(var, 0.0)
    if UNBIASED:
        den = nf - 1.0
        if den > 0.0:
            var = var * nf / den
    inv = 1.0 / tl.sqrt(var)
    invc = tl.where(ccm, inv, 1.0)
    k0 = 0
    for k in tl.range(0, K):
        a0 = k0 * N + cn
        m0 = (k0 < M) & ccm
        x0 = tl.load(x_ptr + a0, mask=m0, other=0.0).to(tl.float32)
        tl.store(out_ptr + a0, x0 * invc, mask=m0)
        a1 = (k0 + 1) * N + cn
        m1 = (k0 + 1 < M) & ccm
        x1 = tl.load(x_ptr + a1, mask=m1, other=0.0).to(tl.float32)
        tl.store(out_ptr + a1, x1 * invc, mask=m1)
        k0 += 2


class ModelNew(torch.nn.Module):
    def __init__(self, dim, unbiased):
        super().__init__()
        self.dim = dim
        self.unbiased = unbiased

    def forward(self, x):
        x = x.contiguous()
        ndim = x.dim()
        dim = self.dim
        if dim < 0:
            dim += ndim
        shp = [int(v) for v in x.shape]
        if ndim == 2:
            M = shp[dim]
            N = shp[0] * shp[1] // M
        else:
            M = shp[dim]
            N = 1
            for i in range(ndim):
                if i != dim:
                    N *= shp[i]
        NBLK = triton.next_power_of_2(max(1, min(N, 64)))
        K = triton.cdiv(M, 2)
        out = torch.empty_like(x)
        _std_div_kernel[(1,)](
            x, out, N, M, K,
            UNBIASED=bool(self.unbiased),
            NBLK=NBLK,
        )
        return out
