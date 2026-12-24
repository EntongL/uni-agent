import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_linear_act_kernel(
    Xp, Wp, Bp, Cp,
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

    offs_b = pid_n * BN + tl.arange(0, BN)
    b_mask = offs_b < N
    bias = tl.load(Bp + offs_b, mask=b_mask, other=0.0).to(tl.float32)
    acc += bias[None, :]

    # GELU tanh approximation (matches torch.nn.functional.gelu default):
    #   0.5*x*(1 + tanh(sqrt(2/pi)*(x + 0.044715*x^3)))
    inner = 0.7978845608028654 * (acc + 0.044715 * acc * acc * acc)
    tanh_val = 1.0 - (2.0 / (1.0 + tl.exp(2.0 * inner)))
    gelu = 0.5 * acc * (1.0 + tanh_val)

    out = tl.maximum(gelu, 0.0)

    c_ptrs = Cp + (offs_m[:, None] * N) + (offs_n[None, :])
    tl.store(c_ptrs, out.to(Cp.dtype.element_ty), mask=mask_m[:, None] & mask_n[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        x = x.contiguous()
        M, K = x.shape
        N = self.out_features
        out = torch.empty((M, N), dtype=x.dtype, device=x.device)
        weight = self.linear.weight  # [N, K]
        bias = self.linear.bias      # [N]

        BM = min(64, triton.next_power_of_2(M))
        BN = min(64, triton.next_power_of_2(N))
        BK = min(64, triton.next_power_of_2(K))
        _fused_linear_act_kernel[(triton.cdiv(M, BM), triton.cdiv(N, BN))](
            x, weight, bias, out, M, N, K,
            x.stride(0), x.stride(1), weight.stride(0), weight.stride(1),
            BM=BM, BN=BN, BK=BK, GROUP_M=8,
        )
        return out
