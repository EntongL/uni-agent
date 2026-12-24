import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _baddbmm_ne_kernel(
    A_ptr, B_ptr, C_ptr, BIAS_ptr, OUT_ptr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
):
    b = tl.program_id(0)
    pm = tl.program_id(1)
    pn = tl.program_id(2)

    offs_m = pm * BM + tl.arange(0, BM)
    offs_n = pn * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    a_ptrs = A_ptr + b * (M * K) + offs_m[:, None] * K + offs_k[None, :]
    b_ptrs = B_ptr + b * (K * N) + offs_k[:, None] * N + offs_n[None, :]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in tl.range(0, K // BK):
        a = tl.load(a_ptrs)
        bmat = tl.load(b_ptrs)
        acc += tl.dot(a, bmat)
        a_ptrs += BK
        b_ptrs += BK * N

    # baddbmm(input, A, B): input broadcast to (B,M,N); acc holds batch1@batch2
    mm = acc.to(A_ptr.dtype.element_ty)
    bias_ptrs = BIAS_ptr + b * (M * N) + offs_m[:, None] * N + offs_n[None, :]
    bias_val = tl.load(bias_ptrs)
    x = (mm.to(tl.float32) + bias_val.to(tl.float32)).to(A_ptr.dtype.element_ty)

    c_ptrs = C_ptr + b * (M * N) + offs_m[:, None] * N + offs_n[None, :]
    c_val = tl.load(c_ptrs)
    out_ptrs = OUT_ptr + b * (M * N) + offs_m[:, None] * N + offs_n[None, :]

    result = x != c_val
    tl.store(out_ptrs, result)


class ModelNew(nn.Module):
    def __init__(self, batch_size, M, N, K, bias_shape):
        super().__init__()
        self.batch_size = batch_size
        self.M = M
        self.N = N
        self.K = K
        self.BM = 32
        self.BN = 32
        self.BK = 16

    def forward(self, A, B, C):
        batch_size = A.shape[0]
        M = A.shape[1]
        K = A.shape[2]
        N = B.shape[2]

        BM, BN, BK = self.BM, self.BN, self.BK
        grid = (batch_size, M // BM, N // BN)
        OUT = torch.empty((batch_size, M, N), dtype=torch.bool, device=A.device)
        _baddbmm_ne_kernel[grid](
            A, B, C, self.bias, OUT,
            BM, BN, BK,
            M, N, K,
        )
        return OUT
