import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _fused_linear_act_kernel(
    Xp, Wp, Bp, Cp,
    M, N, K,
    stride_xm, stride_xk,
    stride_wn, stride_wk,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    # group swizzle for L2 reuse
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

    x_ptrs = Xp + (offs_m[:, None] * stride_xm) + (offs_k[None, :] * stride_xk)
    # weight stored as W[n, k]; we load a [BK, BN] tile
    w_ptrs = Wp + (offs_n[None, :] * stride_wn) + (offs_k[:, None] * stride_wk)

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _k in range(0, tl.cdiv(K, BK)):
        k_mask = offs_k < K
        x_tile = tl.load(x_ptrs, mask=mask_m[:, None] & k_mask[None, :], other=0.0)
        w_tile = tl.load(w_ptrs, mask=mask_n[None, :] & k_mask[:, None], other=0.0)
        acc = tl.dot(x_tile, w_tile, acc)
        x_ptrs += BK * stride_xk
        w_ptrs += BK * stride_wk

    # add bias (row vector over N)
    offs_b = pid_n * BN + tl.arange(0, BN)
    b_mask = offs_b < N
    bias = tl.load(Bp + offs_b, mask=b_mask, other=0.0).to(tl.float32)
    acc += bias[None, :]

    # GELU tanh approximation: 0.5*x*(1+tanh(sqrt(2/pi)*(x+0.044715*x^3)))
    x32 = acc
    inner = 0.7978845608028654 * (x32 + 0.044715 * x32 * x32 * x32)
    # tanh(inner) = 1 - 2/(1+exp(2*inner))
    exp2 = tl.exp(2.0 * inner)
    tanh_val = 1.0 - (2.0 / (1.0 + exp2))
    gelu = 0.5 * x32 * (1.0 + tanh_val)

    # ReLU
    out = tl.maximum(gelu, 0.0)

    c_ptrs = Cp + (offs_m[:, None] * N) + (offs_n[None, :])
    tl.store(c_ptrs, out.to(Cp.dtype.element_ty), mask=mask_m[:, None] & mask_n[None, :])


def _grid(META, M, N):
    return (triton.cdiv(M, META["BM"]), triton.cdiv(N, META["BN"]))


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        # init to match reference nn.Linear (kaiming uniform)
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

        weight = self.weight  # [N, K]
        bias = self.bias      # [N]

        BM = min(64, triton.next_power_of_2(M))
        BN = min(64, triton.next_power_of_2(N))
        BK = min(64, triton.next_power_of_2(K))
        META = {"BM": BM, "BN": BN, "BK": BK}

        _fused_linear_act_kernel[_grid(META, M, N)](
            x, weight, bias, out,
            M, N, K,
            x.stride(0), x.stride(1),
            weight.stride(0), weight.stride(1),
            BM=BM, BN=BN, BK=BK,
            GROUP_M=8,
        )
        return out
