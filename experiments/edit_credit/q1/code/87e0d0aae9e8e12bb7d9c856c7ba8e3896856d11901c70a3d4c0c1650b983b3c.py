import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_kernel(Xp, Rp, M, N, BM: tl.constexpr, BN: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    ptrs = Xp + offs_m[:, None] * N + offs_n[None, :]
    x = tl.load(ptrs, mask=mask, other=0.0)
    r = tl.maximum(x, 0.0)
    tl.store(Rp + offs_m[:, None] * N + offs_n[None, :], r, mask=mask)


@triton.jit
def _gemm_kernel(Xp, Wp, Bp, Op, M, N, K,
                 BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    mask_m = offs_m < M
    mask_n = offs_n < N

    # X row-major [M, K], stride (K, 1)
    x_ptrs = Xp + offs_m[:, None] * K + offs_k[None, :]
    # W row-major [N, K] (Linear weight), we need W[n, k]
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
    o_ptrs = Op + offs_m[:, None] * N + offs_n[None, :]
    tl.store(o_ptrs, acc.to(Op.dtype.element_ty), mask=mask_m[:, None] & mask_n[None, :])


@triton.jit
def _finalize_kernel(Xp, AnyOutp, Outp, M, N,
                     BN: tl.constexpr):
    # Each program handles one row (m) and loops over n in tiles.
    pid_m = tl.program_id(0)
    if pid_m >= M:
        return
    offs_n = tl.arange(0, BN)
    anyv = 0
    base = Xp + pid_m * N
    n = 0
    # loop over columns
    for _ in range(0, tl.cdiv(N, BN)):
        mask = (n + offs_n) < N
        x = tl.load(base + (n + offs_n), mask=mask, other=0.0)
        anyv = tl.maximum(anyv, tl.sum(tl.where(x > 0, 1, 0)))
        n += BN
    anyv = tl.max(tl.where(anyv > 0, 1, 0))
    # store any
    tl.store(AnyOutp + pid_m, anyv)
    # recompute and store final
    n = 0
    for _ in range(0, tl.cdiv(N, BN)):
        mask = (n + offs_n) < N
        x = tl.load(base + (n + offs_n), mask=mask, other=0.0)
        pos = x > 0
        res = (pos & (anyv > 0)).to(Outp.dtype.element_ty)
        tl.store(Outp + pid_m * N + (n + offs_n), res, mask=mask)
        n += BN


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.w1 = torch.empty(hidden_size, input_size, dtype=torch.float32)
        self.b1 = torch.empty(hidden_size, dtype=torch.float32)
        self.w2 = torch.empty(hidden_size, hidden_size, dtype=torch.float32)
        self.b2 = torch.empty(hidden_size, dtype=torch.float32)
        # initialize with same distribution as nn.Linear (kaiming uniform)
        self._init_param(self.w1, self.b1, input_size)
        self._init_param(self.w2, self.b2, hidden_size)

    def _init_param(self, w, b, fan_in):
        nn.init.kaiming_uniform_(w, a=math.sqrt(5))
        bound = 1.0 / math.sqrt(fan_in)
        nn.init.uniform_(b, -bound, bound)

    def forward(self, x):
        dev = x.device
        x = x.to(torch.float32)
        M, K = x.shape
        H = self.hidden_size
        BM = min(triton.next_power_of_2(M), 64)
        BN1 = min(triton.next_power_of_2(H), 64)
        BK1 = min(triton.next_power_of_2(K), 64)
        # relu1 buffer
        r1 = torch.empty(M, H, dtype=torch.float32, device=dev)
        # gemm1: x @ w1.T + b1 -> y1 (before relu)
        y1 = torch.empty(M, H, dtype=torch.float32, device=dev)
        _gemm_kernel[(triton.cdiv(M, BM), triton.cdiv(H, BN1))](
            x, self.w1, self.b1, y1, M, H, K,
            BM=BM, BN=BN1, BK=BK1)
        # relu1
        _relu_kernel[(triton.cdiv(M, BM), triton.cdiv(H, BN1))](
            y1, r1, M, H, BM=BM, BN=BN1)
        # gemm2: r1 @ w2.T + b2 -> y2 (before relu)
        BM2 = min(triton.next_power_of_2(M), 64)
        BN2 = min(triton.next_power_of_2(H), 64)
        BK2 = min(triton.next_power_of_2(H), 64)
        y2 = torch.empty(M, H, dtype=torch.float32, device=dev)
        _gemm_kernel[(triton.cdiv(M, BM2), triton.cdiv(H, BN2))](
            r1, self.w2, self.b2, y2, M, H, H,
            BM=BM2, BN=BN2, BK=BK2)
        # relu2 -> x (reuse r1 as relu2 buffer)
        _relu_kernel[(triton.cdiv(M, BM2), triton.cdiv(H, BN2))](
            y2, r1, M, H, BM=BM2, BN=BN2)
        # finalize: any + logical_and
        out = torch.empty(M, H, dtype=torch.bool, device=dev)
        anyout = torch.empty(M, dtype=torch.int32, device=dev)
        BNf = min(triton.next_power_of_2(H), 128)
        _finalize_kernel[(M,)](r1, anyout, out, M, H, BN=BNf)
        return out


import math
