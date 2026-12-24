import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gemm_relu_kernel(
    A, B, Bias, C,
    M, N, K,
    stride_am, stride_ak,
    stride_bn, stride_bk,
    stride_cm, stride_cn,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    a_ptrs = A + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
    b_ptrs = B + offs_n[None, :] * stride_bn + offs_k[:, None] * stride_bk

    mask_m = offs_m < M
    mask_n = offs_n < N

    # fp64 matmul via explicit product-sum (no tl.dot, which rejects fp64 on this
    # backend). Matches a host-fp64 reference closely.
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float64)
    for _ in range(0, K, BLOCK_K):
        a = tl.load(a_ptrs, mask=mask_m[:, None], other=0.0).to(tl.float64)
        b = tl.load(b_ptrs, mask=mask_n[None, :], other=0.0).to(tl.float64)
        acc += tl.sum(a[:, :, None] * b[None, :, :], axis=1)
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk

    bias = tl.load(Bias + offs_n, mask=mask_n, other=0.0).to(tl.float64)
    acc = acc + bias[None, :]
    acc = tl.maximum(acc, 0.0)

    c_ptrs = C + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
    tl.store(c_ptrs, acc.to(C.dtype.element_ty), mask=mask_m[:, None] & mask_n[None, :])


@triton.jit
def _softmax_hardtanh_kernel(
    X, Out,
    N,
    stride_xm, stride_xn,
    stride_om, stride_on,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)

    offs_n = tl.arange(0, BLOCK_N)
    mask = offs_n < N

    x = tl.load(X + row * stride_xm + offs_n * stride_xn, mask=mask, other=float("-inf")).to(tl.float64)

    m = tl.max(x, axis=0)
    e = tl.exp(x - m)
    e = tl.where(mask, e, 0.0)
    s = tl.sum(e, axis=0)
    p = e / s

    p = tl.minimum(tl.maximum(p, -1.0), 1.0)

    tl.store(Out + row * stride_om + offs_n * stride_on, p.to(Out.dtype.element_ty), mask=mask)


@triton.jit
def _gemm_kernel(
    A, B, Bias, C,
    M, N, K,
    stride_am, stride_ak,
    stride_bn, stride_bk,
    stride_cm, stride_cn,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    a_ptrs = A + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
    b_ptrs = B + offs_n[None, :] * stride_bn + offs_k[:, None] * stride_bk

    mask_m = offs_m < M
    mask_n = offs_n < N

    # fp64 matmul via explicit product-sum (no tl.dot, which rejects fp64 on this
    # backend). Matches a host-fp64 reference closely.
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float64)
    for _ in range(0, K, BLOCK_K):
        a = tl.load(a_ptrs, mask=mask_m[:, None], other=0.0).to(tl.float64)
        b = tl.load(b_ptrs, mask=mask_n[None, :], other=0.0).to(tl.float64)
        acc += tl.sum(a[:, :, None] * b[None, :, :], axis=1)
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk

    bias = tl.load(Bias + offs_n, mask=mask_n, other=0.0).to(tl.float64)
    acc = acc + bias[None, :]

    c_ptrs = C + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
    tl.store(c_ptrs, acc.to(C.dtype.element_ty), mask=mask_m[:, None] & mask_n[None, :])


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes):
        super().__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        M, K = x.shape
        N = self.fc1.out_features
        C = self.fc2.out_features

        # Compute the linear/relu/softmax/hardtanh/linear chain in fp64 so it
        # matches a host-fp64 reference; store intermediates and the output in
        # fp64.
        xd = x.to(torch.float64)
        w1 = self.fc1.weight.to(torch.float64)
        b1 = self.fc1.bias.to(torch.float64)
        w2 = self.fc2.weight.to(torch.float64)
        b2 = self.fc2.bias.to(torch.float64)

        h = torch.empty((M, N), device=x.device, dtype=torch.float64)
        grid1 = (triton.cdiv(M, 16), triton.cdiv(N, 16))
        _gemm_relu_kernel[grid1](
            xd, w1, b1, h,
            M, N, K,
            xd.stride(0), xd.stride(1),
            w1.stride(0), w1.stride(1),
            h.stride(0), h.stride(1),
            BLOCK_M=16, BLOCK_N=16, BLOCK_K=8,
        )

        p = torch.empty((M, N), device=x.device, dtype=torch.float64)
        _softmax_hardtanh_kernel[(M,)](
            h, p,
            N,
            h.stride(0), h.stride(1),
            p.stride(0), p.stride(1),
            BLOCK_N=512,
        )

        out = torch.empty((M, C), device=x.device, dtype=torch.float64)
        grid2 = (triton.cdiv(M, 16), triton.cdiv(C, 16))
        _gemm_kernel[grid2](
            p, w2, b2, out,
            M, C, N,
            p.stride(0), p.stride(1),
            w2.stride(0), w2.stride(1),
            out.stride(0), out.stride(1),
            BLOCK_M=16, BLOCK_N=16, BLOCK_K=8,
        )
        return out
