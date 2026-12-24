import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_store_kernel(x_ptr, y_ptr, out_ptr,
                       B, M, K, N,
                       BM: tl.constexpr, BK: tl.constexpr, BN: tl.constexpr):
    b = tl.program_id(0)
    pm = tl.program_id(1)
    pn = tl.program_id(2)

    rm = pm * BM + tl.arange(0, BM)
    rn = pn * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)

    mm = rm < M
    nn = rn < N
    kk = rk < K

    # x: (B, M, K) ; y: (B, K, N)
    x_base = x_ptr + b * M * K
    y_base = y_ptr + b * K * N

    acc = tl.zeros((BM, BN), dtype=x_ptr.dtype.element_ty)
    for k in range(0, K, BK):
        kkk = k + rk
        amask = mm[:, None] & (kkk[None, :] < K)
        bmask = (kkk[:, None] < K) & nn[None, :]
        a = tl.load(x_base + rm[:, None] * K + kkk[None, :], mask=amask, other=0.0)
        bb = tl.load(y_base + kkk[:, None] * N + rn[None, :], mask=bmask, other=0.0)
        acc += tl.dot(a, bb)

    out_base = out_ptr + b * M * N
    offs = out_base + rm[:, None] * N + rn[None, :]
    tl.store(offs, acc, mask=(mm[:, None] & nn[None, :]))


@triton.jit
def _sum_to_scalar_kernel(out_ptr, scalar_ptr, total,
                          TILE: tl.constexpr):
    offs = tl.arange(0, TILE)
    mask = offs < total
    vals = tl.load(out_ptr + offs, mask=mask, other=0.0)
    s = tl.sum(vals)
    tl.store(scalar_ptr, s)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        B, M, K = x.shape
        N = y.shape[2]

        device = x.device
        out = torch.empty((B, M, N), device=device, dtype=x.dtype)
        scalar = torch.empty((), device=device, dtype=x.dtype)

        BMp = triton.next_power_of_2(min(64, M))
        BNp = triton.next_power_of_2(min(64, N))
        BKp = triton.next_power_of_2(min(64, K))
        BMp = max(BMp, 16)
        BNp = max(BNp, 16)
        BKp = max(BKp, 16)

        grid = (B, triton.cdiv(M, BMp), triton.cdiv(N, BNp))
        _bmm_store_kernel[grid](x, y, out, B, M, K, N,
                                BM=BMp, BK=BKp, BN=BNp)

        total = B * M * N
        TILE = triton.next_power_of_2(total)
        _sum_to_scalar_kernel[(1,)](out, scalar, total, TILE=TILE)
        return scalar
