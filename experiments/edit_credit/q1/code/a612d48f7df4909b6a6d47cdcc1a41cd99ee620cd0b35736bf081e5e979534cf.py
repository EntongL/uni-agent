import torch
import triton
import triton.language as tl


@triton.jit
def _mm_fmod_kernel(
    A, B, C,
    M, N, K,
    stride_am, stride_ak,
    stride_bk, stride_bn,
    stride_cm, stride_cn,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    rmask = rm < M
    cmask = rn < N
    rsel = tl.where(rmask, rm, 0)
    csel = tl.where(cmask, rn, 0)
    a_ptrs = A + rsel[:, None] * stride_am + rk[None, :] * stride_ak
    b_ptrs = B + rk[:, None] * stride_bk + csel[None, :] * stride_bn
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, K // BK):
        a = tl.load(a_ptrs)
        b = tl.load(b_ptrs)
        acc += tl.dot(a, b)
        a_ptrs += BK * stride_ak
        b_ptrs += BK * stride_bk
    f = acc.to(tl.int32, bitcast=True)
    f2 = f + 0x7FFF8000
    f2 = (f2 & 0x7FFF8000) + (f2 >> 16)
    f2 = (f2 & 0xFFFFFFFE) + ((f2 >> 1) & 1)
    f2 = (f2 & 0x80000000) | (f2 & 0x7FFFFF)
    ff = f2.to(tl.float32, bitcast=True)
    m = tl.abs(acc)
    q = tl.floor(m * ff)
    res = tl.where(m < 1e-4, tl.where(m < 2.0, acc, acc - 2.0), acc - q * 2.0)
    omask = rmask[:, None] & cmask[None, :]
    tl.store(C + rsel[:, None] * stride_cm + csel[None, :] * stride_cn, res, mask=omask)


def _launch(A, B, C, M, N, K):
    BM, BN, BK = 16, 16, 16
    _mm_fmod_kernel[(triton.cdiv(M, BM), triton.cdiv(N, BN))](
        A, B, C, M, N, K,
        A.stride(0), A.stride(1), B.stride(0), B.stride(1), C.stride(0), C.stride(1),
        BM=BM, BN=BN, BK=BK,
    )


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        A = x.contiguous()
        B = y.contiguous()
        M, K = A.shape
        K2, N = B.shape
        C = torch.empty((M, N), device=A.device, dtype=A.dtype)
        _launch(A, B, C, M, N, K)
        return C
