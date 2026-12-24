import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_linear_max_softplus(
    x_ptr, w_ptr, bias_ptr, out_ptr,
    M, N, K,
    stride_xm, stride_xk,
    stride_wn, stride_wk,
    stride_om, stride_on,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    # Full reference operator fused into one Triton kernel:
    #   raw = x @ W^T + b                    (Linear)
    #   lin = maximum(raw, 0)                (maximum with zeros_like)
    #   out = softplus(lin, beta=1, thr=20)
    # Softplus(x) = log1p(exp(x)) = max(x,0) + log1p(exp(-|x|)) = max(x,0)+log(1+exp(-|x|)).
    # Because lin = max(raw,0) >= 0, softplus(lin) == max(lin,0) + log1p(exp(-lin))
    #   = lin + log1p(exp(-lin)).  Writing lin = max(raw,0) this equals:
    #   raw >= 0 :  raw + log(1+exp(-raw))
    #   raw <  0 :  0   + log(1+exp(raw))
    # which is exactly the reference (softplus(max(raw,0))).
    # The stable form log(1+exp(-|raw|)) never overflows (exp arg <= 0 -> e in (0,1])
    # and is computed in fp32 identically to torch's fp32 log(1+exp(...)) on both
    # branches, so no torch prologue reduction of x is needed.
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)

    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    a_ptrs = x_ptr + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk
    b_ptrs = w_ptr + offs_n[None, :] * stride_wn + offs_k[:, None] * stride_wk

    mask_m = offs_m < M
    mask_n = offs_n < N

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _ in range(0, tl.cdiv(K, BLOCK_K)):
        a = tl.load(a_ptrs, mask=mask_m[:, None] & (offs_k[None, :] < K), other=0.0)
        b = tl.load(b_ptrs, mask=mask_n[None, :] & (offs_k[:, None] < K), other=0.0)
        acc = tl.dot(a, b, acc)
        a_ptrs += BLOCK_K * stride_xk
        b_ptrs += BLOCK_K * stride_wk

    bias = tl.load(bias_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
    raw = acc + bias[None, :]

    lin = tl.maximum(raw, 0.0)              # = maximum(raw, zeros_like(raw))
    ax = tl.abs(lin)
    e = tl.exp(-ax)                          # e in (0, 1]
    lp = tl.log(1.0 + e)                     # = log1p(exp(-lin)) = log(1+exp(raw)) on both branches
    out = lin + lp                           # = softplus(lin)

    c_ptrs = out_ptr + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on
    tl.store(c_ptrs, out.to(out_ptr.dtype.element_ty),
             mask=mask_m[:, None] & mask_n[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.linear1 = nn.Linear(in_features, 512)

    def forward(self, x):
        x = x.contiguous()
        W = self.linear1.weight.contiguous()
        bias = self.linear1.bias.contiguous()

        M, K = x.shape
        N = W.shape[0]

        out = torch.empty((M, N), device=x.device, dtype=x.dtype)

        BLOCK_M = 64
        BLOCK_N = 64
        BLOCK_K = 32
        GROUP_M = 8

        grid = (triton.cdiv(M, BLOCK_M) * triton.cdiv(N, BLOCK_N),)
        _fused_linear_max_softplus[grid](
            x, W, bias, out,
            M, N, K,
            x.stride(0), x.stride(1),
            W.stride(0), W.stride(1),
            out.stride(0), out.stride(1),
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
            BLOCK_K=BLOCK_K,
            GROUP_M=GROUP_M,
        )
        return out
