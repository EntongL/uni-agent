import torch
import triton
import triton.language as tl


@triton.jit
def _mm_fmod_kernel(
    X, Y, Out,
    M, N, K,
    stride_xm, stride_xk,
    stride_yk, stride_yn,
    stride_om, stride_on,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    x_ptrs = X + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk
    y_ptrs = Y + offs_k[:, None] * stride_yk + offs_n[None, :] * stride_yn

    mask_m = offs_m < M
    mask_n = offs_n < N

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, K, BK):
        a = tl.load(x_ptrs, mask=mask_m[:, None] & (offs_k[None, :] < K), other=0.0)
        b = tl.load(y_ptrs, mask=(offs_k[:, None] < K) & mask_n[None, :], other=0.0)
        acc += tl.dot(a, b)
        x_ptrs += BK * stride_xk
        y_ptrs += BK * stride_yk

    # fmod(acc, 2): fmod(x, 2) = x - 2*trunc(x/2), trunc toward zero.
    # trunc(t) = floor(t) for t >= 0 else ceil(t).
    two = 2.0
    t = acc / two
    fl = tl.floor(t)
    cl = tl.ceil(t)
    q = tl.where(t >= 0.0, fl, cl)
    res = acc - q * two

    out_ptrs = Out + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on
    tl.store(out_ptrs, res, mask=mask_m[:, None] & mask_n[None, :])


def _next_pow2(v: int) -> int:
    n = 1
    while n < v:
        n <<= 1
    return n


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        M, K = x.shape
        K2, N = y.shape
        out = torch.empty((M, N), dtype=x.dtype, device=x.device)

        BM = _next_pow2(min(64, M))
        BN = _next_pow2(min(64, N))
        BK = _next_pow2(min(32, K))

        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _mm_fmod_kernel[grid](
            x, y, out,
            M, N, K,
            x.stride(0), x.stride(1),
            y.stride(0), y.stride(1),
            out.stride(0), out.stride(1),
            BM=BM, BN=BN, BK=BK,
        )
        return out
