import torch
import triton
import triton.language as tl


@triton.jit
def _std_div_kernel(
    x_ptr, out_ptr,
    M, K1, K2, K3, K4,
    MBLK: tl.constexpr, CBLK: tl.constexpr,
    UNBIASED: tl.constexpr,
):
    pr = tl.arange(0, MBLK)
    pc = tl.arange(0, CBLK)
    prm = pr < M
    pcm = pc < K3
    pboth = prm[:, None] & pcm[None, :]
    m32 = M.to(tl.float32)

    rbase = (K2 + K1 + 1) * K3 + K3
    rstr = K3 + K1 * K3 + K1
    cbase = (K2 + K1 + 1) * K3
    cstr = K1 + 1
    xaddr = pr[:, None] * rstr + pc[None, :] * cstr

    csum = tl.zeros((CBLK,), dtype=tl.float32)
    cq = tl.zeros((CBLK,), dtype=tl.float32)
    k0 = 0
    for k in tl.range(0, K4):
        off = (cbase + k0) * M + xaddr
        xm = tl.load(x_ptr + off, mask=pboth, other=0.0).to(tl.float32)
        csum += tl.sum(xm, 0)
        cq += tl.sum(xm * xm, 0)
        k0 += MBLK
    mean = csum / m32
    var = cq / m32 - mean * mean
    var = tl.maximum(var, 0.0)
    if UNBIASED:
        dd = m32 - 1.0
        if dd > 0.0:
            var = var * m32 / dd
    inv = 1.0 / tl.sqrt(var)

    k0 = 0
    for k in tl.range(0, K4):
        off = (cbase + k0) * M + xaddr
        xm = tl.load(x_ptr + off, mask=pboth, other=0.0).to(tl.float32)
        tl.store(out_ptr + off, xm * inv[None, :], mask=pboth)
        k0 += MBLK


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
        M = shp[dim]
        K1 = 1
        K2 = 1
        K3 = 1
        for i in range(ndim):
            if i < dim:
                K1 *= shp[i]
            elif i > dim:
                K3 *= shp[i]
        if ndim > 1:
            for i in range(dim + 1, ndim - 1):
                K2 *= shp[i]
        MBLK = triton.next_power_of_2(max(1, min(M, 32)))
        CBLK = triton.next_power_of_2(max(1, min(K3, 128)))
        K4 = triton.cdiv(M, MBLK)
        out = torch.empty_like(x)
        _std_div_kernel[(1,)](
            x, out,
            M, K1, K2, K3, K4,
            MBLK=MBLK, CBLK=CBLK,
            UNBIASED=bool(self.unbiased),
        )
        return out
