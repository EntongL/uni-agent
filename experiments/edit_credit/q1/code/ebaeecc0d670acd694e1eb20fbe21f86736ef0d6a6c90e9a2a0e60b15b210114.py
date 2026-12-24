import math
import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gemm_relu_kernel(Xp, Wp, Bp, Rp, M, N, K,
                      BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # Y = relu(X @ W^T + B);  X row-major [M,K], W row-major [N,K] (Linear weight)
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    mask_m = offs_m < M
    mask_n = offs_n < N

    x_ptrs = Xp + offs_m[:, None] * K + offs_k[None, :]
    w_ptrs = Wp + offs_n[:, None] * K + offs_k[None, :]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, tl.cdiv(K, BK)):
        k_mask = offs_k < K
        x = tl.load(x_ptrs, mask=mask_m[:, None] & k_mask[None, :], other=0.0)
        w = tl.load(w_ptrs, mask=mask_n[:, None] & k_mask[None, :], other=0.0)
        acc += tl.dot(x, tl.trans(w))
        x_ptrs += BK
        w_ptrs += BK

    bias = tl.load(Bp + offs_n, mask=mask_n, other=0.0)
    acc = acc + bias[None, :]
    acc = tl.maximum(acc, 0.0)
    o_ptrs = Rp + offs_m[:, None] * N + offs_n[None, :]
    tl.store(o_ptrs, acc, mask=mask_m[:, None] & mask_n[None, :])


@triton.jit
def _finalize_kernel(Xp, Outp, M, N, BN: tl.constexpr):
    # X = relu output of layer2 [M,N]; out[i,j] = (any_k X[i,k]>0) AND (X[i,j]>0)
    pid_m = tl.program_id(0)
    offs_n = tl.arange(0, BN)
    base = Xp + pid_m * N
    # pass 1: row any
    anyv = tl.zeros((BN,), dtype=tl.int32)
    for n in range(0, tl.cdiv(N, BN)):
        mask = (n + offs_n) < N
        x = tl.load(base + (n + offs_n), mask=mask, other=0.0)
        anyv = tl.maximum(anyv, (x > 0).to(tl.int32))
    row_any = tl.max(anyv)
    # pass 2: store
    for n in range(0, tl.cdiv(N, BN)):
        mask = (n + offs_n) < N
        x = tl.load(base + (n + offs_n), mask=mask, other=0.0)
        res = (x > 0) & (row_any > 0)
        tl.store(Outp + pid_m * N + (n + offs_n), res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)

    def forward(self, x):
        x = x.contiguous()
        x = x.to(torch.float32)
        M, K = x.shape
        H = self.hidden_size
        dev = x.device

        w1 = self.fc1.weight.detach().to(torch.float32)
        b1 = self.fc1.bias.detach().to(torch.float32)
        w2 = self.fc2.weight.detach().to(torch.float32)
        b2 = self.fc2.bias.detach().to(torch.float32)

        BM = min(triton.next_power_of_2(max(M, 1)), 64)
        BN1 = min(triton.next_power_of_2(H), 64)
        BK1 = min(triton.next_power_of_2(K), 64)

        r1 = torch.empty(M, H, dtype=torch.float32, device=dev)
        _gemm_relu_kernel[(triton.cdiv(M, BM), triton.cdiv(H, BN1))](
            x, w1, b1, r1, M, H, K, BM=BM, BN=BN1, BK=BK1)

        BN2 = min(triton.next_power_of_2(H), 64)
        BK2 = min(triton.next_power_of_2(H), 64)
        x2 = torch.empty(M, H, dtype=torch.float32, device=dev)
        _gemm_relu_kernel[(triton.cdiv(M, BM), triton.cdiv(H, BN2))](
            r1, w2, b2, x2, M, H, H, BM=BM, BN=BN2, BK=BK2)

        out = torch.empty(M, H, dtype=torch.bool, device=dev)
        BNf = min(triton.next_power_of_2(H), 128)
        _finalize_kernel[(M,)](x2, out, M, H, BN=BNf)
        return out
