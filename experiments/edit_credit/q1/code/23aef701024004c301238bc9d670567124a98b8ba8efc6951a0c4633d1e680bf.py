import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _fused_two_gemm_kernel(
    X, W1, B1, W2, B2, H, OUT,
    M, N1, K1, N2,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    NUM_M: tl.constexpr, NUM_N: tl.constexpr,
):
    pid = tl.program_id(0)
    pid_m = pid // NUM_N
    pid_n = pid % NUM_N

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    # ---- layer 1: h = softplus(x @ W1^T + B1) / 2.0 ----
    a_ptrs = X + offs_m[:, None] * K1 + offs_k[None, :]
    b_ptrs = W1 + offs_n[None, :] * K1 + offs_k[:, None]
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, K1, BK):
        a = tl.load(a_ptrs)
        b = tl.load(b_ptrs)
        acc += tl.dot(a, b)
        a_ptrs += BK
        b_ptrs += BK
    bias = tl.load(B1 + offs_n)
    acc = acc + bias[None, :]
    sp = tl.log(1.0 + tl.exp(-tl.abs(acc))) + tl.maximum(acc, 0.0)
    sp = sp * 0.5
    c_ptrs = H + offs_m[:, None] * N1 + offs_n[None, :]
    tl.store(c_ptrs, sp.to(H.dtype.element_ty))

    # ---- layer 2: out = h @ W2^T + B2 (same m,n tile; h ready in this program) ----
    a_ptrs = H + offs_m[:, None] * N1 + offs_k[None, :]
    b_ptrs = W2 + offs_n[None, :] * N1 + offs_k[:, None]
    acc2 = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, N1, BK):
        a = tl.load(a_ptrs)
        b = tl.load(b_ptrs)
        acc2 += tl.dot(a, b)
        a_ptrs += BK
        b_ptrs += BK
    bias2 = tl.load(B2 + offs_n)
    acc2 = acc2 + bias2[None, :]
    c_ptrs2 = OUT + offs_m[:, None] * N2 + offs_n[None, :]
    tl.store(c_ptrs2, acc2.to(OUT.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super().__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, output_size)
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size

    def forward(self, x):
        x = x.contiguous()
        M = x.shape[0]
        K1 = self.input_size
        N1 = self.hidden_size
        N2 = self.output_size

        w1 = self.fc1.weight  # (N1, K1)
        b1 = self.fc1.bias    # (N1,)
        w2 = self.fc2.weight  # (N2, N1)
        b2 = self.fc2.bias    # (N2,)

        h = torch.empty((M, N1), device=x.device, dtype=x.dtype)
        out = torch.empty((M, N2), device=x.device, dtype=x.dtype)

        BM = 64
        BN = 64
        BK = 32

        num_m = triton.cdiv(M, BM)
        num_n = triton.cdiv(N1, BN)
        grid = (num_m * num_n,)
        _fused_two_gemm_kernel[grid](x, w1, b1, w2, b2, h, out,
                                     M, N1, K1, N2,
                                     BM=BM, BN=BN, BK=BK,
                                     NUM_M=num_m, NUM_N=num_n)

        return out
