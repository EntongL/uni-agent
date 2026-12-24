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
    pid = tl.program_id(0)
    pid_m = tl.program_id(1)
    pid_n = tl.program_id(2)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    a_base = A_ptr + pid * M * K
    b_base = B_ptr + pid * K * N
    c_base = C_ptr + pid * M * N
    o_base = out_ptr + pid * M * N

    a_ptrs = a_base + offs_m[:, None] * K + offs_k[None, :]
    b_ptrs = b_base + offs_k[:, None] * N + offs_n[None, :]

    acc = tl.zeros((BM, BN), dtype=torch.float32)
    for _ in range(0, K, BK):
        a = tl.load(a_ptrs)
        b = tl.load(b_ptrs)
        acc = tl.dot(a, b, acc)
        a_ptrs += BK
        b_ptrs += BK * N

    bias_ptrs = a_base  # placeholder unused
    bias_ptrs = bias_ptr + pid * M * N + offs_m[:, None] * N + offs_n[None, :]
    bias = tl.load(bias_ptrs)
    x = acc + bias.to(torch.float32)

    c_ptrs = c_base + offs_m[:, None] * N + offs_n[None, :]
    c = tl.load(c_ptrs)
    res = (x != c.to(torch.float32)).to(torch.int8)

    o_ptrs = o_base + offs_m[:, None] * N + offs_n[None, :]
    tl.store(o_ptrs, res)


class ModelNew(nn.Module):
    def __init__(self, batch_size, M, N, K, bias_shape):
        super().__init__()
        self.batch_size = batch_size
        self.M = M
        self.N = N
        self.K = K
        self.bias = nn.Parameter(torch.randn(batch_size, M, N))

    def forward(self, A, B, C):
        Bsz, M, K = A.shape
        N = B.shape[-1]
        out = torch.empty((Bsz, M, N), dtype=torch.int8, device=A.device)

        BM = 16
        BN = 16
        BK = 16

        grid = (Bsz, triton.cdiv(M, BM), triton.cdiv(N, BN))
        _baddbmm_ne_kernel[grid](
            self.bias, A, B, C, out,
            M, N, K,
            BM=BM, BN=BN, BK=BK,
        )
        return out
