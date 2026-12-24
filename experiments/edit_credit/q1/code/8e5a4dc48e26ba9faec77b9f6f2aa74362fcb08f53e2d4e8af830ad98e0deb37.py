import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _baddbmm_ne_kernel(
    A_ptr, B_ptr, C_ptr, BIAS_ptr, OUT_ptr,
    BM, BN, BK,
    M, N, K,
):
    b = tl.program_id(0)
    pid_m = tl.program_id(1)
    pid_n = tl.program_id(2)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    a_ptrs = A_ptr + b * (M * K) + offs_m[:, None] * K + offs_k[None, :]
    b_ptrs = B_ptr + b * (K * N) + offs_k[:, None] * N + offs_n[None, :]

    m2 = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    k_mask = offs_k < K

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in tl.range(0, (K + BK - 1) // BK):
        a = tl.load(a_ptrs, mask=(offs_m[:, None] < M) & k_mask[None, :], other=0.0)
        bmat = tl.load(b_ptrs, mask=k_mask[:, None] & (offs_n[None, :] < N), other=0.0)
        acc += tl.dot(a, bmat)
        a_ptrs += BK
        b_ptrs += BK * N

    # baddbmm: input (broadcast (B,M,N)) + batch1 @ batch2
    bias_ptrs = BIAS_ptr + b * (M * N) + offs_m[:, None] * N + offs_n[None, :]
    bias_val = tl.load(bias_ptrs, mask=m2, other=0.0)
    x = (acc + bias_val.to(tl.float32)).to(A_ptr.dtype.element_ty)

    c_ptrs = C_ptr + b * (M * N) + offs_m[:, None] * N + offs_n[None, :]
    out_ptrs = OUT_ptr + b * (M * N) + offs_m[:, None] * N + offs_n[None, :]
    c_val = tl.load(c_ptrs, mask=m2, other=0.0)

    result = x != c_val
    tl.store(out_ptrs, result, mask=m2)


class ModelNew(nn.Module):
    def __init__(self, batch_size, M, N, K, bias_shape):
        super().__init__()
        self.batch_size = batch_size
        self.M = M
        self.N = N
        self.K = K
        self.bias = nn.Parameter(torch.randn(batch_size, M, N))

    def forward(self, A, B, C):
        batch_size = A.shape[0]
        M = A.shape[1]
        K = A.shape[2]
        N = B.shape[2]

        BM = max(min(triton.next_power_of_2(M), M), 16)
        BN = max(min(triton.next_power_of_2(N), N), 16)
        BK = max(min(triton.next_power_of_2(K), K), 16)

        grid = (batch_size, triton.cdiv(M, BM), triton.cdiv(N, BN))
        OUT = torch.empty((batch_size, M, N), dtype=torch.bool, device=A.device)
        _baddbmm_ne_kernel[grid](
            A, B, C, self.bias, OUT,
            BM, BN, BK,
            M, N, K,
        )
        return OUT
