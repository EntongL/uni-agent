import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_sum_kernel(x_ptr, y_ptr, scalar_ptr,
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

    x_base = x_ptr + b * M * K
    y_base = y_ptr + b * K * N

    acc = tl.zeros((BM, BN), dtype=x_ptr.dtype.element_ty)
    for k in range(0, K, BK):
        kk = k + rk
        kmask = kk < K
        a = tl.load(x_base + rm[:, None] * K + kk[None, :],
                    mask=(mm[:, None] & kmask[None, :]), other=0.0)
        bb = tl.load(y_base + kk[:, None] * N + rn[None, :],
                     mask=(kmask[:, None] & nn[None, :]), other=0.0)
        acc += tl.dot(a, bb)

    tsum = tl.sum(tl.where(mm[:, None] & nn[None, :], acc, 0.0))
    tl.atomic_add(scalar_ptr, tsum)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        B, M, K = x.shape
        N = y.shape[2]

        device = x.device
        scalar = torch.zeros((), device=device, dtype=x.dtype)

        BM, BN, BK = 64, 64, 64
        grid = (B, triton.cdiv(M, BM), triton.cdiv(N, BN))
        _bmm_sum_kernel[grid](x, y, scalar, B, M, K, N,
                              BM=BM, BN=BN, BK=BK)
        return scalar
