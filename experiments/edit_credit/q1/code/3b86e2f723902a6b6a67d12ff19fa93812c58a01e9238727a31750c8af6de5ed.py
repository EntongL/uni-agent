import torch
import triton
import triton.language as tl


@triton.jit
def _mm_fmod_fp16_dot_utcc_rhe_kernel(
    A, B, C,
    M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    UTCC_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    a_ptrs = A + rm[:, None] * K + rk[None, :]
    b_ptrs = B + rk[:, None] * N + rn[None, :]
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, K // BK):
        a = tl.load(a_ptrs).to(tl.float16)
        b = tl.load(b_ptrs).to(tl.float16)
        acc = tl.dot(a, b, acc)
        a_ptrs += BK
        b_ptrs += BK * N
    fp = acc * 0.5
    qf = fp.to(tl.int32, bitcast=True)
    qm = (qf + 0x7FFFFF) & 0x7FFFFFFF
    qm = (qm & 0xFFFFFFFE) + ((qm >> 1) & 1)
    qf = qm.to(tl.float32, bitcast=True)
    res = acc - qf * 2.0
    tl.store(C + rm[:, None] * N + rn[None, :], res)


def _launch(A, B, C, M, N, K):
    BM, BN, BK = 16, 16, 16
    UTCC_K = 16
    _mm_fmod_fp16_dot_utcc_rhe_kernel[(M // BM, N // BN)](
        A, B, C, M, N, K,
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
