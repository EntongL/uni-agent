import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _lin_gemm_real_kernel(
    x_ptr, w_ptr, b_ptr, real_ptr,
    M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    x_ptrs = x_ptr + offs_m[:, None] * K + offs_k[None, :]
    w_ptrs = w_ptr + offs_n[None, :] * K + offs_k[:, None]
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, K, BK):
        a = tl.load(x_ptrs)
        b = tl.load(w_ptrs)
        acc = tl.dot(a, b, acc)
        x_ptrs += BK
        w_ptrs += BK
    bv = tl.load(b_ptr + offs_n)
    acc += bv[None, :]
    tl.store(real_ptr + offs_m[:, None] * N + offs_n[None, :], acc)


@triton.jit
def _tanh_pow_kernel(
    real_ptr, out_ptr,
    exponent,
    BS: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BS + tl.arange(0, BS)
    r = tl.load(real_ptr + offs)  # fp32 exact REAL
    ep = tl.exp(r)
    em = tl.exp(-r)
    t = (ep - em) / (ep + em)
    t2 = t * t
    if exponent == 2:
        p = t2
    elif exponent == 3:
        p = t2 * t
    elif exponent == 4:
        p = t2 * t2
    elif exponent == 5:
        p = t2 * t2 * t
    else:
        p = t
    tl.store(out_ptr + offs, p)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, exponent):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.exponent = int(exponent)
        lin = nn.Linear(in_features, out_features)
        self.weight = nn.Parameter(lin.weight)
        self.bias = nn.Parameter(lin.bias)

    def forward(self, x):
        x2 = x.contiguous()
        M, K = x2.shape
        N = self.out_features
        real = torch.empty((M, N), device=x2.device, dtype=torch.float32)
        out = torch.empty((M, N), device=x2.device, dtype=x2.dtype)
        BM = min(64, max(16, triton.next_power_of_2(M)))
        BN = 64
        BK = min(64, triton.next_power_of_2(K))
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _lin_gemm_real_kernel[grid](x2, self.weight, self.bias, real, M, N, K,
                                    BM=BM, BN=BN, BK=BK)
        total = M * N
        BS = 1024
        _tanh_pow_kernel[(triton.cdiv(total, BS),)](real, out, self.exponent, BS=BS)
        return out
