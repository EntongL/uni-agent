import torch
import triton
import triton.language as tl


@triton.jit
def _mm_fmod_utcc_kernel(
    A, B, C,
    M, N, K,
    stride_am, stride_ak,
    stride_bk, stride_bn,
    stride_cm, stride_cn,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    UTCC_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_k = tl.program_id(2)
    rk0 = pid_k * BK
    kk = tl.arange(0, UTCC_K)
    kb = rk0 + kk
    kmask = kb < K
    r = pid_m * BM + tl.arange(0, BM)
    c = pid_n * BN + tl.arange(0, BN)
    rmask = r < M
    cmask = c < N
    rsel = tl.where(rmask, r, 0)
    csel = tl.where(cmask, c, 0)
    a_base = A + rsel[:, None] * stride_am
    b_base = B + csel[None, :] * stride_bn
    acc = tl.zeros((BM, BN), dtype=C.dtype.element_ty)
    accp = tl.zeros((BM, BN), dtype=C.dtype.element_ty)
    for i in tl.static_range(UTCC_K):
        a = tl.load(a_base + (rk0 + i) * stride_ak, mask=kmask[i], other=0.0)
        b = tl.load(b_base + (rk0 + i) * stride_bk)
        p = tl.fma(a, b, accp)
        acc += tl.where(p < 0.0, p, p - p)
        accp = p
    out = tl.fmod(acc, 2.0)
    omask = rmask[:, None] & cmask[None, :]
    tl.store(C + rsel[:, None] * stride_cm + csel[None, :] * stride_cn, out, mask=omask)


def _cfg(M, N, K):
    if M <= 128 and N >= 256:
        return 64, 64
    if M <= 128 and N <= 128:
        return 32, 32
    return 64, 64


def _launch(A, B, C, M, N, K):
    BM, BN = _cfg(M, N, K)
    BK = 8
    UTCC_K = 8
    _mm_fmod_utcc_kernel[(triton.cdiv(M, BM), triton.cdiv(N, BN), triton.cdiv(K, BK))](
        A, B, C, M, N, K,
        A.stride(0), A.stride(1), B.stride(0), B.stride(1), C.stride(0), C.stride(1),
        BM=BM, BN=BN, BK=BK, UTCC_K=UTCC_K,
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
