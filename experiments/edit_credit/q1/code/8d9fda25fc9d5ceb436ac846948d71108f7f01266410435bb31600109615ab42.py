import torch
import triton
import triton.language as tl


@triton.jit
def _mm_fmod_kernel(
    A, B, C,
    M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)

    a_ptrs = A + rm[:, None] * K + rk[None, :]
    b_ptrs = B + rk[:, None] * N + rn[None, :]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _k in range(0, K, BK):
        a = tl.load(a_ptrs)
        b = tl.load(b_ptrs)
        acc += tl.dot(a, b)
        a_ptrs += BK
        b_ptrs += BK * N

    out = tl.fmod(acc, 2.0)

    c_ptrs = C + rm[:, None] * N + rn[None, :]
    tl.store(c_ptrs, out)


def _next_pow2(x):
    n = 1
    while n < x:
        n <<= 1
    return n


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        y = y.contiguous()
        M, K = x.shape
        K2, N = y.shape

        C = torch.empty((M, N), device=x.device, dtype=x.dtype)

        BM = _next_pow2(max(M, 16))
        BM = min(BM, 64)
        BM = max(BM, 16)
        BN = 64
        BK = 32

        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _mm_fmod_kernel[grid](x, y, C, M, N, K, BM=BM, BN=BN, BK=BK)
        return C


def get_inputs():
    x = torch.randn(64, 128)
    y = torch.randn(128, 1024)
    return [x, y]


def get_init_inputs():
    return []
