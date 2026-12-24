import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _gemm_kernel(A, B, C,
                 M, N, K,
                 BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # C[M, N] = A[M, K] @ B[N, K]^T   (B is the Linear weight, row-major [N, K])
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    a_ptrs = A + offs_m[:, None] * K + offs_k[None, :]
    b_ptrs = B + offs_n[:, None] * K + offs_k[None, :]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, K, BK):
        a = tl.load(a_ptrs)
        b = tl.load(b_ptrs)
        acc += tl.dot(a, tl.trans(b))
        a_ptrs += BK
        b_ptrs += BK

    c_ptrs = C + offs_m[:, None] * N + offs_n[None, :]
    tl.store(c_ptrs, acc.to(C.dtype.element_ty))


@triton.jit
def _softplus_div_kernel(X, Y, total, BLOCK: tl.constexpr):
    # Y = softplus(X) / 2.0
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total
    x = tl.load(X + offs, mask=mask)
    # softplus(x) = max(x, 0) + log1p(exp(-|x|)), computed without tl.log1p
    ax = tl.abs(x)
    sp = tl.maximum(x, 0.0) + tl.log(1.0 + tl.exp(-ax))
    y = sp * 0.5
    tl.store(Y + offs, y, mask=mask)


def _gemm(a, w, out):
    M, K = a.shape
    N = w.shape[0]
    BM = min(64, triton.next_power_of_2(M))
    BN = min(64, triton.next_power_of_2(N))
    BK = min(32, triton.next_power_of_2(K))
    grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
    _gemm_kernel[grid](a, w, out, M, N, K, BM=BM, BN=BN, BK=BK)
    return out


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super().__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        x = x.contiguous()
        M, K = x.shape
        H = self.fc1.out_features
        O = self.fc2.out_features

        w1 = self.fc1.weight
        b1 = self.fc1.bias
        w2 = self.fc2.weight
        b2 = self.fc2.bias

        h = torch.empty((M, H), device=x.device, dtype=x.dtype)
        _gemm(x, w1, h)
        h += b1

        act = torch.empty((M, H), device=x.device, dtype=x.dtype)
        total = M * H
        BLOCK = 256
        _softplus_div_kernel[(triton.cdiv(total, BLOCK),)](h, act, total, BLOCK=BLOCK)

        out = torch.empty((M, O), device=x.device, dtype=x.dtype)
        _gemm(act, w2, out)
        out += b2
        return out
