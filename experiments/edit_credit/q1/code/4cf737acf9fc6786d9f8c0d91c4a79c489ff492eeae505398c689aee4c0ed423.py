import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gemm_relu_kernel(A, B, Bias, Out, M, N, K,
                       stride_am, stride_ak,
                       stride_bn, stride_bk,
                       stride_om, stride_on,
                       BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
                       BLOCK_K: tl.constexpr, GROUP_M: tl.constexpr,
                       APPLY_RELU: tl.constexpr):
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_am = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)) % M
    offs_bn = (pid_n * BLOCK_N + tl.arange(0, BLOCK_N)) % N
    offs_k = tl.arange(0, BLOCK_K)

    a_ptrs = A + (offs_am[:, None] * stride_am + offs_k[None, :] * stride_ak)
    b_ptrs = B + (offs_bn[None, :] * stride_bn + offs_k[:, None] * stride_bk)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _ in range(0, tl.cdiv(K, BLOCK_K)):
        a = tl.load(a_ptrs)
        b = tl.load(b_ptrs)
        acc = tl.dot(a, b, acc)
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk

    bias = tl.load(Bias + offs_bn)
    acc = acc + bias[None, :]
    if APPLY_RELU:
        acc = tl.maximum(acc, 0.0)
    out_ptrs = Out + offs_am[:, None] * stride_om + offs_bn[None, :] * stride_on
    tl.store(out_ptrs, acc)


@triton.jit
def _row_softmax_kernel(X, M, N,
                        stride_xm, stride_xn,
                        BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    ptrs = X + row * stride_xm + offs * stride_xn
    x = tl.load(ptrs, mask=mask, other=float('-inf'))
    xmax = tl.max(x, axis=0)
    e = tl.exp(x - xmax)
    e = tl.where(mask, e, 0.0)
    s = tl.sum(e, axis=0)
    out = e / s
    tl.store(ptrs, out, mask=mask)


@triton.jit
def _gemm_bias_kernel(A, B, Bias, Out, M, N, K,
                      stride_am, stride_ak,
                      stride_bn, stride_bk,
                      stride_om, stride_on,
                      BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
                      BLOCK_K: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    mask_m = offs_m < M
    mask_n = offs_n < N

    a_ptrs = A + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
    b_ptrs = B + offs_n[None, :] * stride_bn + offs_k[:, None] * stride_bk

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _ in range(0, tl.cdiv(K, BLOCK_K)):
        a = tl.load(a_ptrs, mask=mask_m[:, None], other=0.0)
        b = tl.load(b_ptrs, mask=mask_n[None, :], other=0.0)
        acc = tl.dot(a, b, acc)
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk

    bias = tl.load(Bias + offs_n, mask=mask_n, other=0.0)
    acc = acc + bias[None, :]
    out_ptrs = Out + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on
    tl.store(out_ptrs, acc, mask=mask_m[:, None] & mask_n[None, :])


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes):
        super().__init__()
        # Build weights exactly like the reference (nn.Linear init), so the
        # parameter tensors match the golden model bit-for-bit on the NPU.
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        x = x.contiguous()
        M, K = x.shape
        N1 = self.fc1.out_features
        N2 = self.fc2.out_features

        H = self.fc1.weight          # (K, N1)
        B1 = self.fc1.bias           # (N1,)
        W2 = self.fc2.weight         # (N1, N2)
        B2 = self.fc2.bias           # (N2,)

        # fc1: h1 = relu(x @ H + B1)
        h1 = torch.empty((M, N1), device=x.device, dtype=x.dtype)
        BM, BN, BK = 16, 32, 32
        grid1 = (triton.cdiv(M, BM) * triton.cdiv(N1, BN),)
        _gemm_relu_kernel[grid1](
            x, H, B1, h1, M, N1, K,
            x.stride(0), x.stride(1),
            H.stride(0), H.stride(1),
            h1.stride(0), h1.stride(1),
            BLOCK_M=BM, BLOCK_N=BN, BLOCK_K=BK, GROUP_M=8,
            APPLY_RELU=True,
        )

        # softmax over the hidden dimension (dim=1); hardtanh(-1,1) is a no-op
        # on softmax output in (0,1).
        grid_s = (M,)
        _row_softmax_kernel[grid_s](
            h1, M, N1,
            h1.stride(0), h1.stride(1),
            BLOCK_N=512,
        )

        # fc2: out = h1 @ W2 + B2
        out = torch.empty((M, N2), device=x.device, dtype=x.dtype)
        grid2 = (triton.cdiv(M, 16), triton.cdiv(N2, 16))
        _gemm_bias_kernel[grid2](
            h1, W2, B2, out, M, N2, N1,
            h1.stride(0), h1.stride(1),
            W2.stride(0), W2.stride(1),
            out.stride(0), out.stride(1),
            BLOCK_M=16, BLOCK_N=16, BLOCK_K=32,
        )
        return out


def get_inputs():
    return [torch.randn(16, 784)]


def get_init_inputs():
    return [784, 500, 10]
