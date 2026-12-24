import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bmm_bias_ne_kernel(
    a_ptr, b_ptr, bias_ptr, c_ptr, out_ptr,
    M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    b = tl.program_id(2)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    a_base = a_ptr + b * M * K
    b_base = b_ptr + b * K * N
    a_ptrs = a_base + offs_m[:, None] * K + offs_k[None, :]
    b_ptrs = b_base + offs_k[:, None] * N + offs_n[None, :]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, K, BK):
        a = tl.load(a_ptrs)
        bmat = tl.load(b_ptrs)
        acc += tl.dot(a, bmat)
        a_ptrs += BK
        b_ptrs += BK * N

    bias_base = bias_ptr + b * M * N
    bias_ptrs = bias_base + offs_m[:, None] * N + offs_n[None, :]
    bias = tl.load(bias_ptrs)
    acc = acc + bias.to(tl.float32)

    c_base = c_ptr + b * M * N
    c_ptrs = c_base + offs_m[:, None] * N + offs_n[None, :]
    cval = tl.load(c_ptrs)
    cval32 = cval.to(tl.float32)

    result = (acc != cval32)
    out_base = out_ptr + b * M * N
    out_ptrs = out_base + offs_m[:, None] * N + offs_n[None, :]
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
        Bsz, M, K = A.shape
        _, _, N = B.shape
        out = torch.empty((Bsz, M, N), dtype=torch.bool, device=A.device)

        BM = 16 if M % 16 == 0 else 8
        BN = 16 if N % 16 == 0 else 8
        BK = 16 if K % 16 == 0 else 8

        grid = (M // BM, N // BN, Bsz)
        _bmm_bias_ne_kernel[grid](
            A, B, self.bias, C, out,
            M, N, K,
            BM=BM, BN=BN, BK=BK,
        )
        return out
