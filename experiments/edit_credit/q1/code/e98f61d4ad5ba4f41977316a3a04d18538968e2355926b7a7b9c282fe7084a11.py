import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _dot(A, B, M, N, K, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    offs_m = tl.arange(0, BM)
    offs_n = tl.arange(0, BN)
    mask_m = offs_m < M
    mask_n = offs_n < N
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BK)):
        offs_k = k * BK + tl.arange(0, BK)
        mask_k = offs_k < K
        a = tl.load(A + (offs_m[:, None] * K) + offs_k[None, :],
                    mask=mask_m[:, None] & mask_k[None, :], other=0.0)
        b = tl.load(B + (offs_k[:, None] * N) + offs_n[None, :],
                    mask=mask_k[:, None] & mask_n[None, :], other=0.0)
        acc += tl.dot(a, b)
    return acc, mask_m, mask_n


@triton.jit
def _fwd1_kernel(x_ptr, w1t_ptr, b1_ptr, h_ptr, M, N, K,
                 BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid = tl.program_id(0)
    num_n = tl.cdiv(N, BN)
    pid_m = pid // num_n
    pid_n = pid % num_n
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    a_ptr = x_ptr + (offs_m[:, None] * K)
    b_ptr = w1t_ptr + (offs_k := tl.arange(0, BK)) * N
    acc, mask_m, mask_n = _dot(a_ptr, b_ptr, M, N, K, BM, BN, BK)
    acc += tl.load(b1_ptr + offs_n, mask=mask_n, other=0.0)[None, :]
    acc = tl.maximum(acc, 0.0)
    c = acc.to(h_ptr.dtype.element_ty)
    tl.store(h_ptr + (offs_m[:, None] * N) + offs_n[None, :], c,
             mask=mask_m[:, None] & mask_n[None, :])


@triton.jit
def _fwd2_kernel(h_ptr, w2t_ptr, b2_ptr, out_ptr, M, N, K,
                 clamp_min, clamp_max,
                 BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid = tl.program_id(0)
    num_n = tl.cdiv(N, BN)
    pid_m = pid // num_n
    pid_n = pid % num_n
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    a_ptr = h_ptr + (offs_m[:, None] * K)
    b_ptr = w2t_ptr + (offs_k := tl.arange(0, BK)) * N
    acc, mask_m, mask_n = _dot(a_ptr, b_ptr, M, N, K, BM, BN, BK)
    acc += tl.load(b2_ptr + offs_n, mask=mask_n, other=0.0)[None, :]
    acc = tl.minimum(tl.maximum(acc, clamp_min), clamp_max)
    c = acc.to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + (offs_m[:, None] * N) + offs_n[None, :], c,
             mask=mask_m[:, None] & mask_n[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, clamp_min, clamp_max, module_dict):
        super().__init__()
        self.module_dict = nn.ModuleDict(module_dict)
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max
        self.in_features = in_features
        self.out_features = out_features
        self.w1t = module_dict["linear1"].weight.detach().t().contiguous()
        self.b1 = module_dict["linear1"].bias.detach()
        self.w2t = module_dict["linear2"].weight.detach().t().contiguous()
        self.b2 = module_dict["linear2"].bias.detach()

    def forward(self, x):
        M = x.shape[0]
        K1 = self.in_features
        N1 = self.out_features
        K2 = N1
        N2 = K1
        x = x.contiguous()
        h = torch.empty(M, N1, device=x.device, dtype=x.dtype)
        _fwd1_kernel[(16,)](x, self.w1t, self.b1, h, M, N1, K1,
                            BM=32, BN=32, BK=32)
        out = torch.empty(M, N2, device=x.device, dtype=x.dtype)
        _fwd2_kernel[(16,)](h, self.w2t, self.b2, out, M, N2, K2,
                            self.clamp_min, self.clamp_max,
                            BM=32, BN=32, BK=32)
        return out
