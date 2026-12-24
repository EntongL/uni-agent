import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _matmul_kernel(a_ptr, b_ptr, c_ptr, M, N, K,
                   BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid = tl.program_id(0)
    num_n = tl.cdiv(N, BN)
    pid_m = pid // num_n
    pid_n = pid % num_n
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    mask_m = offs_m < M
    mask_n = offs_n < N
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BK)):
        offs_k = k * BK + tl.arange(0, BK)
        mask_k = offs_k < K
        a = tl.load(a_ptr + (offs_m[:, None] * K) + offs_k[None, :],
                    mask=mask_m[:, None] & mask_k[None, :], other=0.0)
        b = tl.load(b_ptr + (offs_k[:, None] * N) + offs_n[None, :],
                    mask=mask_k[:, None] & mask_n[None, :], other=0.0)
        acc += tl.dot(a, b)
    c = acc.to(c_ptr.dtype.element_ty)
    tl.store(c_ptr + (offs_m[:, None] * N) + offs_n[None, :], c,
             mask=mask_m[:, None] & mask_n[None, :])


@triton.jit
def _relu_kernel(x_ptr, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    tl.store(x_ptr + offs, tl.maximum(x, 0.0), mask=mask)


@triton.jit
def _clamp_kernel(x_ptr, N, clamp_min, clamp_max, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    x = tl.minimum(tl.maximum(x, clamp_min), clamp_max)
    tl.store(x_ptr + offs, x, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, clamp_min, clamp_max, module_dict):
        super().__init__()
        self.module_dict = nn.ModuleDict(module_dict)
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max
        self.in_features = in_features
        self.out_features = out_features

    def _matmul(self, a, b, out):
        M, K = a.shape
        N = b.shape[1]
        BM, BN, BK = 32, 32, 32
        grid = (((M + BM - 1) // BM) * ((N + BN - 1) // BN),)
        _matmul_kernel[grid](a, b, out, M, N, K, BM=BM, BN=BN, BK=BK)
        return out

    def forward(self, x):
        w1 = self.module_dict["linear1"].weight
        b1 = self.module_dict["linear1"].bias
        w2 = self.module_dict["linear2"].weight
        b2 = self.module_dict["linear2"].bias

        x = x.contiguous()
        h = torch.empty(x.shape[0], self.out_features, device=x.device, dtype=x.dtype)
        self._matmul(x, w1.t().contiguous(), h)
        h += b1
        total1 = h.numel()
        _relu_kernel[(total1 // 1024 + 1,)](h, total1, BLOCK=1024)

        out = torch.empty(x.shape[0], self.in_features, device=x.device, dtype=x.dtype)
        self._matmul(h, w2.t().contiguous(), out)
        out += b2
        total2 = out.numel()
        _clamp_kernel[(total2 // 1024 + 1,)](out, total2,
                                             self.clamp_min, self.clamp_max,
                                             BLOCK=1024)
        return out
