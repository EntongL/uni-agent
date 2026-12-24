import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_linear_relu_any_and(x_ptr, w1_ptr, b1_ptr, w2_ptr, b2_ptr, out_ptr,
                               N1, K,
                               BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    kmask = offs_k < K
    a_ptrs = x_ptr + offs_m[:, None] * K + offs_k[None, :]
    b1_ptrs = w1_ptr + offs_n[:, None] * K + offs_k[None, :]
    acc = tl.zeros((BM, BN), dtype=x_ptr.dtype.element_ty)
    for _ in range(K // BK):
        a = tl.load(a_ptrs, mask=kmask[None, :], other=0.0)
        b = tl.load(b1_ptrs, mask=kmask[None, :], other=0.0)
        acc = tl.dot(a, tl.trans(b), acc)
        a_ptrs += BK
        b1_ptrs += BK
    acc += tl.load(b1_ptr + offs_n)[None, :]
    x1 = tl.maximum(acc, 0.0)
    b2_ptrs = w2_ptr + offs_n[:, None] * N1 + offs_k[None, :]
    acc2 = tl.zeros((BM, BN), dtype=x_ptr.dtype.element_ty)
    for _ in range(N1 // BK):
        b2 = tl.load(b2_ptrs, mask=(offs_k < N1)[None, :], other=0.0)
        acc2 = tl.dot(x1, tl.trans(b2), acc2)
        b2_ptrs += BK
    acc2 += tl.load(b2_ptr + offs_n)[None, :]
    x2 = tl.maximum(acc2, 0.0)
    pos = x2 > 0.0
    anyrow = tl.max(pos.to(tl.int1), 1)
    res = (anyrow[:, None] != 0) & pos
    tl.store(out_ptr + offs_m[:, None] * N1 + offs_n[None, :], res)


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.w1 = nn.Parameter(torch.empty((hidden_size, input_size), dtype=torch.float32))
        self.b1 = nn.Parameter(torch.empty((hidden_size,), dtype=torch.float32))
        self.w2 = nn.Parameter(torch.empty((hidden_size, hidden_size), dtype=torch.float32))
        self.b2 = nn.Parameter(torch.empty((hidden_size,), dtype=torch.float32))

    def forward(self, x):
        K = self.input_size
        N1 = self.hidden_size
        x = x.contiguous()
        M = x.shape[0]
        out = torch.empty((M, N1), dtype=torch.bool, device=x.device)
        BM = 64
        BN = 64
        BK = 64
        _fused_linear_relu_any_and[(triton.cdiv(M, BM),)](
            x, self.w1, self.b1, self.w2, self.b2, out, N1, K,
            BM=BM, BN=BN, BK=BK)
        return out
