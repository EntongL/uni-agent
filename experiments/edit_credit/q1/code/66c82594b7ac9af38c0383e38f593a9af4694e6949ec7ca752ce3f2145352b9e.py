import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _one_hot_kernel(X, O, C):
    b = tl.program_id(0)
    x = tl.load(X + b)
    c = tl.arange(0, 128)
    mask = c < C
    val = (c == x).to(tl.float32)
    tl.store(O + b * C + c, val, mask=mask)


@triton.jit
def _linear_relu_kernel(A, W, B, O, M, K, N, BM: tl.constexpr, BN: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, K)
    mask_m = offs_m < M
    mask_n = offs_n < N
    a_ptrs = A + offs_m[:, None] * K + offs_k[None, :]
    w_ptrs = W + offs_k[:, None] * N + offs_n[None, :]
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, K):
        a = tl.load(a_ptrs, mask=mask_m[:, None], other=0.0)
        w = tl.load(w_ptrs, mask=mask_n[None, :], other=0.0)
        acc += tl.dot(a, w)
        a_ptrs += 1
        w_ptrs += K * N
    b = tl.load(B + offs_n, mask=mask_n, other=0.0)
    acc += b[None, :]
    acc = tl.maximum(acc, 0.0)
    o_ptrs = O + offs_m[:, None] * N + offs_n[None, :]
    tl.store(o_ptrs, acc, mask=mask_m[:, None] & mask_n[None, :])


class ModelNew(nn.Module):
    def __init__(self, classes, embedding_dim):
        super().__init__()
        self.classes = classes
        self.embedding_dim = embedding_dim
        self.lin = nn.Linear(classes, embedding_dim)
        self.act = nn.ReLU()

    def forward(self, x):
        x = x.contiguous()
        B = x.shape[0]
        C = self.classes
        N = self.embedding_dim
        one = torch.empty((B, C), device=x.device, dtype=torch.float32)
        _one_hot_kernel[(B,)](x, one, C)
        out = torch.empty((B, N), device=x.device, dtype=torch.float32)
        BM = min(triton.next_power_of_2(B), 64)
        BN = min(triton.next_power_of_2(N), 64)
        grid = (triton.cdiv(B, BM), triton.cdiv(N, BN))
        _linear_relu_kernel[grid](one, self.lin.weight, self.lin.bias, out, B, C, N, BM=BM, BN=BN)
        return out


def get_inputs():
    batch_size = 32
    classes = 10
    return [torch.randint(0, classes, (batch_size,))]


def get_init_inputs():
    return [10, 512]
