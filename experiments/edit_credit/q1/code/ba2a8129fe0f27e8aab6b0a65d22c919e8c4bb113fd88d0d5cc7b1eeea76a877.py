import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _baddbmm_ne_kernel(
    bias_ptr, A_ptr, B_ptr, C_ptr, out_ptr,
    M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_b = tl.program_id(2)

    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)

    a_ptrs = A_ptr + pid_b * M * K + rm[:, None] * K + rk[None, :]
    b_ptrs = B_ptr + pid_b * K * N + rk[:, None] * N + rn[None, :]

    acc = tl.zeros((BM, BN), dtype=A_ptr.dtype.element_ty)
    for _k in range(0, tl.cdiv(K, BK)):
        a = tl.load(a_ptrs)
        b = tl.load(b_ptrs)
        acc += tl.dot(a, b)
        a_ptrs += BK
        b_ptrs += BK * N

    bias_ptrs = bias_ptr + pid_b * M * N + rm[:, None] * N + rn[None, :]
    bias_val = tl.load(bias_ptrs)
    x = acc + bias_val

    c_ptrs = C_ptr + pid_b * M * N + rm[:, None] * N + rn[None, :]
    c_val = tl.load(c_ptrs)

    result = (x != c_val)
    tl.store(out_ptr + pid_b * M * N + rm[:, None] * N + rn[None, :], result)


class ModelNew(nn.Module):
    def __init__(self, batch_size, M, N, K, bias_shape):
        super().__init__()
        self.batch_size = batch_size
        self.M = M
        self.N = N
        self.K = K
        self.bias = nn.Parameter(torch.randn(batch_size, M, N))

    def forward(self, A, B, C):
        Bsz = A.shape[0]
        M = A.shape[1]
        K = A.shape[2]
        N = B.shape[2]

        out = torch.empty((Bsz, M, N), dtype=torch.bool, device=A.device)

        BM = 32
        BN = 64
        BK = 16

        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN), Bsz)
        _baddbmm_ne_kernel[grid](
            self.bias, A, B, C, out,
            M, N, K,
            BM=BM, BN=BN, BK=BK,
        )
        return out
