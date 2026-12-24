import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _rawgemm_kernel(
    Xp, Wp, Cp,
    M, N, K,
    sxm, sxk,
    swn, swk,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    num_pid_m = tl.cdiv(M, BM)
    num_pid_n = tl.cdiv(N, BN)
    group_size = GROUP_M * num_pid_n
    group_id = pid_m // group_size
    first_pid_m = group_id * GROUP_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + (pid_m % group_size) % group_size_m
    pid_n = (pid_m % group_size) // group_size_m

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    mask_m = offs_m < M
    mask_n = offs_n < N

    x_ptrs = Xp + (offs_m[:, None] * sxm) + (offs_k[None, :] * sxk)
    w_ptrs = Wp + (offs_n[None, :] * swn) + (offs_k[:, None] * swk)

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _k in range(0, tl.cdiv(K, BK)):
        k_mask = offs_k < K
        xt = tl.load(x_ptrs, mask=mask_m[:, None] & k_mask[None, :], other=0.0)
        wt = tl.load(w_ptrs, mask=mask_n[None, :] & k_mask[:, None], other=0.0)
        acc = tl.dot(xt, wt, acc)
        x_ptrs += BK * sxk
        w_ptrs += BK * swk

    c_ptrs = Cp + (offs_m[:, None] * N) + (offs_n[None, :])
    tl.store(c_ptrs, acc.to(Cp.dtype.element_ty), mask=mask_m[:, None] & mask_n[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        w = torch.empty((out_features, in_features), dtype=torch.float32)
        nn.init.kaiming_uniform_(w, a=5 ** 0.5)
        bound = 1 / (in_features ** 0.5)
        b = torch.empty((out_features,), dtype=torch.float32)
        nn.init.uniform_(b, -bound, bound)
        self.register_buffer("weight", w)
        self.register_buffer("bias", b)

    def forward(self, x):
        x = x.contiguous()
        M, K = x.shape
        N = self.out_features
        out = torch.empty((M, N), dtype=x.dtype, device=x.device)
        weight = self.weight
        BM = min(64, triton.next_power_of_2(M))
        BN = min(64, triton.next_power_of_2(N))
        BK = min(64, triton.next_power_of_2(K))
        _rawgemm_kernel[(triton.cdiv(M, BM), triton.cdiv(N, BN))](
            x, weight, out, M, N, K,
            x.stride(0), x.stride(1), weight.stride(0), weight.stride(1),
            BM=BM, BN=BN, BK=BK, GROUP_M=8,
        )
        return out


# importable local mirror: CPU torch identity of ModelNew.forward math
def _mm_forward(x, W):
    return torch.mm(x, W.t())
