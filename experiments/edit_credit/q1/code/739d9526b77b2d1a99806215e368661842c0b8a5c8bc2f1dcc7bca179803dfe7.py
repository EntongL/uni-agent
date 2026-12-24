import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_two_linear_kernel(
    X_ptr, W1_ptr, B1_ptr, W2_ptr, B2_ptr, OUT_ptr,
    M, K1, N1, N2,
    stride_xm, stride_xk,
    stride_w1n, stride_w1k,
    stride_w2n, stride_w2k,
    stride_om, stride_on,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K1: tl.constexpr,
    BLOCK_K2: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    # out[m, n2] = sum_{n1} sum_{k1} x[m,k1]*W1[n1,k1] * W2[n2,n1] + b1[n1]*W2[n2,n1] + b2[n2]
    #            = sum_{n1} (x @ W1^T)[m,n1] * W2[n2,n1]  +  (b1 @ W2^T)[n2]  +  b2[n2]
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N2, BLOCK_N)
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = offs_m < M
    mask_n = offs_n < N2

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=X_ptr.dtype.element_ty)
    offs_k1 = tl.arange(0, BLOCK_K1)
    offs_k2 = tl.arange(0, BLOCK_K2)

    for n1_start in range(0, N1, BLOCK_K2):
        offs_n1 = n1_start + offs_k2
        mask_n1 = offs_n1 < N1

        # W2[n2, n1] tile -> (BLOCK_N, BLOCK_K2)
        w2_ptrs = W2_ptr + (offs_n[:, None] * stride_w2n + offs_n1[None, :] * stride_w2k)
        w2 = tl.load(w2_ptrs, mask=mask_n[:, None] & mask_n1[None, :], other=0.0)

        # (x @ W1^T)[m, n1] tile -> (BLOCK_M, BLOCK_K2)
        x_ptrs = X_ptr + (offs_m[:, None] * stride_xm + offs_k1[None, :] * stride_xk)
        w1_ptrs = W1_ptr + (offs_n1[:, None] * stride_w1n + offs_k1[None, :] * stride_w1k)
        h = tl.zeros((BLOCK_M, BLOCK_K2), dtype=X_ptr.dtype.element_ty)
        for _ in range(0, tl.cdiv(K1, BLOCK_K1)):
            x = tl.load(x_ptrs, mask=mask_m[:, None] & (offs_k1[None, :] < K1), other=0.0)
            w1 = tl.load(w1_ptrs, mask=mask_n1[:, None] & (offs_k1[None, :] < K1), other=0.0)
            h += tl.dot(x, w1)
            x_ptrs += BLOCK_K1 * stride_xk
            w1_ptrs += BLOCK_K1 * stride_w1k

        # add hidden bias row: b1[n1] -> (BLOCK_K2,) broadcast over m
        b1 = tl.load(B1_ptr + offs_n1, mask=mask_n1, other=0.0)
        h += b1[None, :].to(h.dtype)

        # acc[m, n2] += sum_{n1} h[m, n1] * W2[n2, n1]
        acc += tl.dot(h, tl.trans(w2))

    b2 = tl.load(B2_ptr + offs_n, mask=mask_n, other=0.0)
    acc += b2[None, :].to(acc.dtype)

    out_ptrs = OUT_ptr + (offs_m[:, None] * stride_om + offs_n[None, :] * stride_on)
    tl.store(out_ptrs, acc, mask=mask_m[:, None] & mask_n[None, :])


class ModelNew(nn.Module):
    def __init__(self, input_features, hidden_features, output_features):
        super().__init__()
        self.input_features = input_features
        self.hidden_features = hidden_features
        self.output_features = output_features
        self.weight1 = nn.Parameter(torch.randn(hidden_features, input_features))
        self.bias1 = nn.Parameter(torch.randn(hidden_features))
        self.weight2 = nn.Parameter(torch.randn(output_features, hidden_features))
        self.bias2 = nn.Parameter(torch.randn(output_features))

    def forward(self, x):
        M = x.shape[0]
        K1 = self.input_features
        N1 = self.hidden_features
        N2 = self.output_features

        out = torch.empty((M, N2), dtype=x.dtype, device=x.device)

        BM, BN, BK1, BK2, GM = 32, 32, 128, 128, 8
        grid = (triton.cdiv(M, BM) * triton.cdiv(N2, BN),)
        _fused_two_linear_kernel[grid](
            x, self.weight1, self.bias1, self.weight2, self.bias2, out,
            M, K1, N1, N2,
            x.stride(0), x.stride(1),
            self.weight1.stride(0), self.weight1.stride(1),
            self.weight2.stride(0), self.weight2.stride(1),
            out.stride(0), out.stride(1),
            BLOCK_M=BM, BLOCK_N=BN, BLOCK_K1=BK1, BLOCK_K2=BK2, GROUP_M=GM,
        )

        return out
