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
    pm = tl.program_id(0)
    pn = tl.program_id(1)
    pb = tl.program_id(2)

    offs_m = pm * BM + tl.arange(0, BM)
    offs_n = pn * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    base_a = pb * (M * K)
    base_b = pb * (K * N)
    base_c = pb * (M * N)
    base_x = pb * (M * N)

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in tl.range(0, K // BK):
        a_ptrs = A_ptr + base_a + offs_m[:, None] * K + offs_k[None, :]
        b_ptrs = B_ptr + base_b + offs_k[:, None] * N + offs_n[None, :]
        a = tl.load(a_ptrs)
        bmat = tl.load(b_ptrs)
        acc += tl.dot(a, bmat)

    # baddbmm(input, A, B): input broadcast to (B,M,N); acc holds batch1@batch2.
    # bf16 round-trip mirrors torch.baddbmm bf16 output, then ne in bf16.
    x_mm = acc.to(A_ptr.dtype.element_ty)
    bias_ptrs = BIAS_ptr + base_x + offs_m[:, None] * N + offs_n[None, :]
    bias_val = tl.load(bias_ptrs)
    x = x_mm + bias_val
    c_ptrs = C_ptr + base_c + offs_m[:, None] * N + offs_n[None, :]
    c_val = tl.load(c_ptrs)
    out_ptrs = OUT_ptr + base_c + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, x != c_val)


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
        OUT = torch.empty((batch_size, M, N), dtype=torch.bool, device=A.device)
        _baddbmm_ne_kernel[(M // 32, N // 32, batch_size)](
            A, B, C, self.bias, OUT,
            32, 32, 16,
            M, N, K,
            num_warps=4,
        )
        return OUT
