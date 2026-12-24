import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_div_kernel(A, B, C,
                    M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
                    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    bid = tl.program_id(2)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    mask_m = offs_m < M
    mask_n = offs_n < N

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        offs_k = k0 + tl.arange(0, BK)
        kmask = offs_k < K

        # A[m, k]
        a_ptrs = A + bid * M * K + offs_m[:, None] * K + offs_k[None, :]
        a_mask = mask_m[:, None] & kmask[None, :]
        a = tl.load(a_ptrs, mask=a_mask, other=0.0)  # (BM, BK)

        # B[k, n]
        b_ptrs = B + bid * K * N + offs_k[:, None] * N + offs_n[None, :]
        b_mask = kmask[:, None] & mask_n[None, :]
        btile = tl.load(b_ptrs, mask=b_mask, other=0.0)  # (BK, BN)

        # acc += sum_k a[m,k] * btile[k,n]
        acc += tl.sum(a[:, :, None] * btile[None, :, :], axis=1)

    acc = acc * 0.5
    c_ptrs = C + bid * M * N + offs_m[:, None] * N + offs_n[None, :]
    c_mask = mask_m[:, None] & mask_n[None, :]
    tl.store(c_ptrs, acc.to(C.dtype.element_ty), mask=c_mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x1, x2):
        B, M, K = x1.shape
        _, _, N = x2.shape

        x1 = x1.contiguous()
        x2 = x2.contiguous()
        out = torch.empty((B, M, N), dtype=x1.dtype, device=x1.device)

        BM = triton.next_power_of_2(M)
        BN = triton.next_power_of_2(N)
        BK = triton.next_power_of_2(K)

        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN), B)
        _bmm_div_kernel[grid](x1, x2, out, M, N, K, BM=BM, BN=BN, BK=BK)
        return out
