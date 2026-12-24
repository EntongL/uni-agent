import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_clamp_linear(x_ptr, w_ptr, b_ptr, c_ptr,
                          N, K,
                          BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                          EXP: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    offs_e = tl.arange(0, EXP)
    mask_m = offs_m < N
    mask_n = offs_n < K

    # softmax numerator e_i = exp(x_i - rowmax)  (elementwise over i, fp32)
    m = tl.zeros((BM,), dtype=tl.float32)
    for _ in range(0, K, BK):
        xb = tl.load(x_ptr + offs_m[:, None] * K + offs_k[None, :],
                     mask=mask_m[:, None], other=float('-inf')).to(tl.float32)
        m = tl.maximum(m, tl.max(xb, 1))
    e = tl.zeros((BM, EXP), dtype=tl.float32)
    for _ in range(0, K, EXP):
        xb = tl.load(x_ptr + offs_m[:, None] * K + offs_e[None, :],
                     mask=mask_m[:, None], other=float('-inf')).to(tl.float32)
        e += tl.exp(xb - m[:, None])
    # reciprocal of the sum (one fp32 division, NOT a torch softmax sum)
    r = 1.0 / tl.sum(e, 1)

    a_ptrs = x_ptr + offs_m[:, None] * K + offs_k[None, :]
    w_ptrs = w_ptr + offs_k[:, None] * K + offs_n[None, :]
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, K, BK):
        xb = tl.load(a_ptrs, mask=mask_m[:, None], other=0.0).to(tl.float32)
        e_i = tl.exp(xb - m[:, None]) * r[:, None]   # softmax_j, fp32, clamp>=0 (exp>0)
        w = tl.load(w_ptrs, mask=mask_n[None, :], other=0.0).to(tl.float32)
        acc += tl.sum(e_i[:, :, None] * w[None, :, :], axis=1)
        a_ptrs += BK
        w_ptrs += BK * K

    bias = tl.load(b_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
    acc += bias[None, :]
    c_ptrs = c_ptr + offs_m[:, None] * K + offs_n[None, :]
    tl.store(c_ptrs, acc.to(c_ptr.dtype.element_ty),
             mask=mask_m[:, None] & mask_n[None, :])


class ModelNew(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.fc = nn.Linear(1024, num_classes)
        self.num_classes = num_classes
        self.in_features = 1024

    def forward(self, x):
        M = x.shape[0]
        K = self.in_features
        N = self.num_classes
        x = x.contiguous()
        w = self.fc.weight  # [N, K]
        b = self.fc.bias    # [N]
        out = torch.empty((M, N), device=x.device, dtype=x.dtype)
        BM = 4
        BN = 16
        BK = 32
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _softmax_clamp_linear[grid](x, w, b, out, M, K,
                                    BM=BM, BN=BN, BK=BK, EXP=32)
        return out
