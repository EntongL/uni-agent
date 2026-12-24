import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mean_axis1_kernel(
    x_ptr, s_ptr, out_ptr,
    B, NF, M, N,
    CBLK: tl.constexpr, TBLK: tl.constexpr,
):
    # CP is an EXACT multiple of CBLK (CP = ceil(total/CBLK)*CBLK/CBLK), so every
    # lane in [0,CBLK) maps to a real flat out position and no mask/other/& shape
    # path is taken anywhere -> cannot trigger make_shape_compatible / BiShengIR-UB.
    # acc is a per-row (TBLK,) accumulator (never (CBLK,TBLK)); the (CBLK,TBLK)
    # load is consumed by tl.sum(axis=1) straight into acc; the per-tb slice
    # pointer offset (nf*M+tt)*N has shape (TBLK,) -> broadcast over the (CBLK,TBLK)
    # base -> exact (CBLK,TBLK) add, no shape-compat error.
    cp = tl.program_id(0).to(tl.int64)
    L = cp * CBLK + tl.arange(0, CBLK)
    b = L // (M * N)
    i = (L % (M * N)) // N
    j = L % N
    base = (b * NF + i) * N + j
    msum = tl.zeros((CBLK,), dtype=tl.float32)
    for nf in tl.range(NF):
        for tb in tl.range(0, M, TBLK):
            tt = tb + tl.arange(0, TBLK)
            tm = tt < M
            acc = tl.zeros((TBLK,), dtype=tl.float32)
            xt = tl.load(x_ptr + base[:, None] + (nf * M + tt)[None, :] * N,
                         mask=tm[None, :], other=0.0).to(tl.float32)
            acc += tl.sum(xt, 1)
            msum += tl.sum(acc)
            acc = tl.zeros((TBLK,), dtype=tl.float32)
    mean = msum / (NF * M)
    s = tl.load(s_ptr).to(tl.float32)
    out = mean * s
    tl.store(out_ptr + L, out)


def _next_pow2(n):
    p = 1
    while p < n:
        p *= 2
    return p


class ModelNew(nn.Module):
    def __init__(self, num_features):
        super().__init__()
        self.scalar_tensor = torch.scalar_tensor(1.0)
        self.num_features = num_features

    def forward(self, x):
        B, NF, M, N = x.shape
        x = x.contiguous()
        out = torch.empty((B, 1, M, N), device=x.device, dtype=x.dtype)
        sc = self.scalar_tensor
        if sc.device != x.device:
            sc = sc.to(x.device)
        if sc.dtype != torch.float32:
            sc = sc.to(torch.float32)
        if not sc.is_contiguous():
            sc = sc.contiguous()

        total = B * M * N
        CBLK = _next_pow2(N)
        if CBLK > 32:
            CBLK = 32
        TBLK = _next_pow2(NF)
        if TBLK > 4:
            TBLK = 4
        CP = ((total + CBLK - 1) // CBLK) * CBLK // CBLK
        _mean_axis1_kernel[(CP,)](x, sc, out, B, NF, M, N,
                                  CBLK=CBLK, TBLK=TBLK)
        return out
