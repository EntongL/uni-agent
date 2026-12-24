import torch
import triton
import triton.language as tl


@triton.jit
def _mm_neg_flat_kernel(
    A_ptr, B_ptr, C_ptr,
    M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    a_ptrs = A_ptr + offs_m[:, None] * K + offs_k[None, :]
    b_ptrs = B_ptr + offs_k[:, None] * N + offs_n[None, :]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for kk in range(0, K, BK):
        a_mask = (offs_m[:, None] < M) & ((kk + offs_k[None, :]) < K)
        b_mask = ((kk + offs_k[:, None]) < K) & (offs_n[None, :] < N)
        a = tl.load(a_ptrs, mask=a_mask, other=0.0)
        b = tl.load(b_ptrs, mask=b_mask, other=0.0)
        a_flat = tl.reshape(a, (BM, BK))
        b_flat = tl.reshape(b, (BK, BN))
        ab = tl.sum(a_flat[:, :, None] * b_flat[None, :, :], axis=1)
        acc += ab
        a_ptrs += BK
        b_ptrs += BK * N

    c_ptrs = C_ptr + offs_m[:, None] * N + offs_n[None, :]
    c_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    tl.store(c_ptrs, -acc, mask=c_mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.randn(input_size, hidden_size))

    def forward(self, x):
        x = x.contiguous()
        weight = self.weight.contiguous()
        M, K = x.shape
        N = weight.shape[1]
        out = torch.empty((M, N), dtype=x.dtype, device=x.device)
        BM = triton.next_power_of_2(M)
        BN = triton.next_power_of_2(N)
        BK = triton.next_power_of_2(K)
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _mm_neg_flat_kernel[grid](x, weight, out, M, N, K, BM=BM, BN=BN, BK=BK)
        return out
