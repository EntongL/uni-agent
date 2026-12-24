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
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    rk = tl.arange(0, BLOCK_K)

    a_ptrs = A + (rm[:, None] * stride_am + rk[None, :] * stride_ak)
    b_ptrs = B + (rk[:, None] * stride_bk + rn[None, :] * stride_bn)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=C.dtype.element_ty)
    for _k in range(0, tl.cdiv(K, BLOCK_K)):
        a_mask = rk[None, :] < K
        b_mask = rk[:, None] < K
        a = tl.load(a_ptrs, mask=a_mask, other=0.0)
        b = tl.load(b_ptrs, mask=b_mask, other=0.0)
        acc += tl.dot(a, b)
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk

    res = tl.fmod(acc, 2.0)

    c_ptrs = C + (rm[:, None] * stride_cm + rn[None, :] * stride_cn)
    cmask = (rm[:, None] < M) & (rn[None, :] < N)
    tl.store(c_ptrs, res, mask=cmask)


def _cfg(M, N, K):
    if M * N <= 2 * 1024:
        return 16, 16, 16
    if M <= 128 and N >= 256:
        return 64, 64, 32
    if N <= 128:
        return 16, 128, 32
    if M <= 128 and N <= 128:
        return 64, 64, 32
    if M <= 128:
        return 64, 64, 32
    return 64, 64, 32


def _launch(A, B, C, M, N, K):
    BLOCK_M, BLOCK_N, BLOCK_K = _cfg(M, N, K)
    grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
    _mm_fmod_kernel[grid](
        A, B, C,
        M, N, K,
        A.stride(0), A.stride(1),
        B.stride(0), B.stride(1),
        C.stride(0), C.stride(1),
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        BLOCK_K=BLOCK_K,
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
