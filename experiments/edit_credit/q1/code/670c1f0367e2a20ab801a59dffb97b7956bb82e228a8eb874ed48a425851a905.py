import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_relu(x_ptr, w_ptr, b_ptr, out_ptr,
                 N, K,
                 BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    m_mask = offs_m < 65536
    a_ptrs = x_ptr + offs_m[:, None] * K + offs_k[None, :]
    b_ptrs = w_ptr + offs_n[:, None] * K + offs_k[None, :]
    acc = tl.zeros((BM, BN), dtype=x_ptr.dtype.element_ty)
    for _ in range(K // BK):
        a = tl.load(a_ptrs, mask=m_mask[:, None], other=0.0)
        b = tl.load(b_ptrs)
        acc = tl.dot(a, tl.trans(b), acc)
        a_ptrs += BK
        b_ptrs += BK
    acc += tl.load(b_ptr + offs_n)[None, :]
    acc = tl.maximum(acc, 0.0)
    c_ptrs = out_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(c_ptrs, acc, mask=m_mask[:, None])


@triton.jit
def _linear2_relu(x1_ptr, w2_ptr, b2_ptr, out_ptr,
                  N1, N2,
                  BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    m_mask = offs_m < 65536
    a_ptrs = x1_ptr + offs_m[:, None] * N1 + offs_k[None, :]
    c_ptrs = w2_ptr + offs_k[:, None] * N1 + offs_n[None, :]
    acc = tl.zeros((BM, BN), dtype=x1_ptr.dtype.element_ty)
    for _ in range(N1 // BK):
        a = tl.load(a_ptrs, mask=m_mask[:, None], other=0.0)
        c = tl.load(c_ptrs)
        acc = tl.dot(a, c, acc)
        a_ptrs += BK
        c_ptrs += BK * N1
    acc += tl.load(b2_ptr + offs_n)[None, :]
    acc = tl.maximum(acc, 0.0)
    out_ptrs = out_ptr + offs_m[:, None] * N2 + offs_n[None, :]
    tl.store(out_ptrs, acc, mask=m_mask[:, None])


@triton.jit
def _finish(x2_ptr, out_ptr,
            N2,
            BM: tl.constexpr, BN: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    m_mask = offs_m < 65536
    base = x2_ptr + offs_m[:, None] * N2 + offs_n[None, :]
    x2 = tl.load(base, mask=m_mask[:, None], other=0.0)
    gt = x2 > 0.0
    anyrow = tl.max(gt.to(tl.int1), 1)
    res = (anyrow[:, None] != 0) & gt
    tl.store(out_ptr + offs_m[:, None] * N2 + offs_n[None, :], res, mask=m_mask[:, None])


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.input_size = input_size
        self.hidden_size = hidden_size

    def forward(self, x):
        w1 = self.fc1.weight
        b1 = self.fc1.bias
        w2 = self.fc2.weight
        b2 = self.fc2.bias
        K = self.input_size
        N1 = self.hidden_size
        N2 = self.hidden_size
        x = x.contiguous()
        M = x.shape[0]
        dev = x.device
        BM = 64
        BN = 64
        BK = 32
        x1 = torch.empty((M, N1), dtype=x.dtype, device=dev)
        x2 = torch.empty((M, N2), dtype=x.dtype, device=dev)
        out = torch.empty((M, N2), dtype=torch.bool, device=dev)

        _linear_relu[(triton.cdiv(M, BM), triton.cdiv(N1, BN))](
            x, w1, b1, x1, N1, K, BM=BM, BN=BN, BK=BK)
        _linear2_relu[(triton.cdiv(M, BM), triton.cdiv(N2, BN))](
            x1, w2, b2, x2, N1, N2, BM=BM, BN=BN, BK=BK)
        _finish[(triton.cdiv(M, BM), triton.cdiv(N2, BN))](
            x2, out, N2, BM=BM, BN=BN)
        return out
