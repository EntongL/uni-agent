import torch
import triton
import triton.language as tl


@triton.jit
def _ieee_fmod(x, y):
    # IEEE-754 fmod == C fmod == torch.fmod: trunc-toward-zero quotient.
    # Generic (non-suffix) libdevice call resolves to the float overload for the
    # fp32 tensor, returning x - trunc(x / y) * y exactly.
    return tl.inline_asm_elementwise(
        "fmodr $0, $1, $2;",
        "=r,r,r",
        [x, y],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _mm_fmod_kernel(A, B, C,
                    M, N, K,
                    sam, sak, sbk, sbn, scm, scn,
                    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                    GROUP_M: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    num_pid_m = tl.cdiv(M, BM)
    num_pid_n = tl.cdiv(N, BN)
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid_m // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + ((pid_m % num_pid_in_group) % group_size_m)
    pid_n = (pid_m % num_pid_in_group) // group_size_m

    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)

    A_ptrs = A + (rm[:, None] * sam + rk[None, :] * sak)
    B_ptrs = B + (rk[:, None] * sbk + rn[None, :] * sbn)

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _k in range(0, tl.cdiv(K, BK)):
        a_mask = (rm[:, None] < M) & (rk[None, :] < K)
        b_mask = (rk[:, None] < K) & (rn[None, :] < N)
        a = tl.load(A_ptrs, mask=a_mask, other=0.0)
        b = tl.load(B_ptrs, mask=b_mask, other=0.0)
        acc = tl.dot(a, b, acc)
        A_ptrs += BK * sak
        B_ptrs += BK * sbk

    res = _ieee_fmod(acc, 2.0)

    C_ptrs = C + rm[:, None] * scm + rn[None, :] * scn
    c_mask = (rm[:, None] < M) & (rn[None, :] < N)
    tl.store(C_ptrs, res, mask=c_mask)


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

        BM = min(64, _next_pow2(M))
        BN = 64
        BK = min(64, _next_pow2(K))
        GROUP_M = 8

        c = torch.empty((M, N), device=x.device, dtype=torch.float32)

        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _mm_fmod_kernel[grid](
            x, y, c,
            M, N, K,
            x.stride(0), x.stride(1), y.stride(0), y.stride(1), c.stride(0), c.stride(1),
            BM=BM, BN=BN, BK=BK, GROUP_M=GROUP_M,
        )
        return c
