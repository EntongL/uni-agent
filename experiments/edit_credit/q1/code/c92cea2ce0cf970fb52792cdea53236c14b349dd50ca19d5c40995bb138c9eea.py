import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _selu_linear_hswish_kernel(
    a_ptr,        # input, shape [M, K]
    w_ptr,        # Linear weight, shape [N, K]
    b_ptr,        # Linear bias, shape [N]
    out_ptr,      # output, shape [M, N]
    M, N, K,
    stride_am,
    stride_wn,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    # SELU constants (torch.nn.SELU): alpha=1.6732632423543772, scale=1.0507009873554805
    SELU_SCALE: tl.constexpr = 1.0507009873554805
    SELU_C: tl.constexpr = 1.0507009873554805 * (1.0 - 1.6732632423543772)  # scale*(1-alpha)
    LOG2E: tl.constexpr = 1.4426950408889634

    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = tl.minimum(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    mask_m = offs_m < M

    a_ptrs = a_ptr + offs_m[:, None] * stride_am + offs_k[None, :]
    w_ptrs = w_ptr + offs_n[None, :] * stride_wn + offs_k[:, None]

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _ in range(0, tl.cdiv(K, BLOCK_K)):
        k_mask = offs_k < K
        a_mask = mask_m[:, None] & k_mask[None, :]
        w_mask = k_mask[:, None]
        a = tl.load(a_ptrs, mask=a_mask, other=0.0)
        # SELU: scale*x for x>=0 else scale*(1-alpha)*exp(x).
        # exp(x) = exp2(x * log2(e)) via tl.exp2 (core op, avoids tl.exp).
        a_selu = tl.where(
            a < 0.0,
            SELU_C * tl.exp2(a * LOG2E),
            SELU_SCALE * a,
        )
        w = tl.load(w_ptrs, mask=w_mask, other=0.0)
        # Reduction-based matmul (no tl.dot): out[m,n] += sum_k a_selu[m,k]*w[n,k]
        prod = a_selu[:, None, :] * w[None, :, :]
        acc += tl.sum(prod, axis=2)
        a_ptrs += BLOCK_K
        w_ptrs += BLOCK_K

    bias = tl.load(b_ptr + offs_n, mask=offs_n < N, other=0.0)
    acc += bias[None, :]
    # hard_swish: x * hardsigmoid(x) = x * clamp(x/6 + 0.5, 0, 1)
    out = acc * tl.minimum(tl.maximum(acc / 6.0 + 0.5, 0.0), 1.0)
    out = out.to(out_ptr.dtype.element_ty)

    out_ptrs = out_ptr + offs_m[:, None] * N + offs_n[None, :]
    out_mask = mask_m[:, None] & (offs_n[None, :] < N)
    tl.store(out_ptrs, out, mask=out_mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(
            torch.zeros(out_features, in_features, dtype=torch.float32)
        )
        self.bias = nn.Parameter(torch.zeros(out_features, dtype=torch.float32))

    def forward(self, x):
        x = x.contiguous()
        M, K = x.shape
        N = self.out_features
        out = torch.empty((M, N), dtype=x.dtype, device=x.device)
        if M == 0 or N == 0 or K == 0:
            return out
        BLOCK_M = 16
        BLOCK_N = 16
        BLOCK_K = 16
        GROUP_M = 8
        grid = (triton.cdiv(M, BLOCK_M) * triton.cdiv(N, BLOCK_N),)
        _selu_linear_hswish_kernel[grid](
            x,
            self.weight,
            self.bias,
            out,
            M, N, K,
            x.stride(0),
            self.weight.stride(0),
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
            BLOCK_K=BLOCK_K,
            GROUP_M=GROUP_M,
        )
        return out
