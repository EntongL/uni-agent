import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _baddbmm_ne_kernel(
    bias_ptr, A_ptr, B_ptr, C_ptr, out_ptr,
    batch_size, M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_m = tl.program_id(1)
    pid_n = tl.program_id(2)

    m_off = pid_m * BM + tl.arange(0, BM)
    n_off = pid_n * BN + tl.arange(0, BN)
    k_off = tl.arange(0, BK)

    base = pid_b

    a_ptrs = A_ptr + base * M * K + m_off[:, None] * K + k_off[None, :]
    b_ptrs = B_ptr + base * K * N + k_off[:, None] * N + n_off[None, :]

    acc = tl.zeros((BM, BN), dtype=A_ptr.dtype.element_ty)
    for _k in range(0, K, BK):
        a = tl.load(a_ptrs)
        b = tl.load(b_ptrs)
        acc += tl.dot(a, b)
        a_ptrs += BK
        b_ptrs += BK * N

    # bias broadcast: bias[b, m, n]
    bias_ptrs = bias_ptr + base * M * N + m_off[:, None] * N + n_off[None, :]
    bias = tl.load(bias_ptrs)
    x = acc + bias

    c_ptrs = C_ptr + base * M * N + m_off[:, None] * N + n_off[None, :]
    c = tl.load(c_ptrs)

    result = x != c
    out_ptrs = out_ptr + base * M * N + m_off[:, None] * N + n_off[None, :]
    tl.store(out_ptrs, result)


class ModelNew(nn.Module):
    def __init__(self, batch_size, M, N, K, bias_shape):
        super().__init__()
        self.batch_size = batch_size
        self.M = M
        self.N = N
        self.K = K
        self.bias = nn.Parameter(torch.randn(batch_size, M, N))

    def forward(self, A, B, C):
        batch_size, M, K = A.shape
        _, _, N = B.shape
        out = torch.empty((batch_size, M, N), device=A.device, dtype=torch.bool)

        BM = M if M <= 64 else 64
        BN = N if N <= 64 else 64
        BK = K if K <= 16 else 16
        # pad block sizes to powers of two
        BM = triton.next_power_of_2(M)
        BN = triton.next_power_of_2(N)
        BK = triton.next_power_of_2(K)

        grid = (batch_size, triton.cdiv(M, BM), triton.cdiv(N, BN))
        _baddbmm_ne_kernel[grid](
            self.bias, A, B, C, out,
            batch_size, M, N, K,
            BM=BM, BN=BN, BK=BK,
        )
        return out
