import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_div_kernel(A, B, C,
                    Bm: tl.constexpr, Bn: tl.constexpr, K: tl.constexpr,
                    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    b = tl.program_id(2)

    A_ptr = A + b * Bm * K
    B_ptr = B + b * K * Bn
    C_ptr = C + b * Bm * Bn

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    a_ptrs = A_ptr + offs_m[:, None] * K + offs_k[None, :]
    b_ptrs = B_ptr + offs_k[:, None] * Bn + offs_n[None, :]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, K):
        a_tile = tl.load(a_ptrs)
        b_tile = tl.load(b_ptrs)
        acc = tl.dot(a_tile, b_tile, acc)
        a_ptrs += 1
        b_ptrs += BK

    acc = acc * 0.5
    c_ptrs = C_ptr + offs_m[:, None] * Bn + offs_n[None, :]
    tl.store(c_ptrs, acc.to(C.dtype.element_ty))


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x1, x2):
        B, M, K = x1.shape
        _, _, N = x2.shape

        x1 = x1.contiguous()
        x2 = x2.contiguous()
        out = torch.empty((B, M, N), dtype=x1.dtype, device=x1.device)

        BM = min(triton.next_power_of_2(M), 64)
        BN = min(triton.next_power_of_2(N), 64)
        BK = min(triton.next_power_of_2(K), 64)

        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN), B)
        _bmm_div_kernel[grid](x1, x2, out, M, N, K, BM=BM, BN=BN, BK=BK)
        return out
