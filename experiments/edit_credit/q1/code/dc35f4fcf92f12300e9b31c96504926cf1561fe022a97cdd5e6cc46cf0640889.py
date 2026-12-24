import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gemm_relu(x_ptr, w_ptr, b_ptr, y_ptr,
               M, N, K,
               stride_xm, stride_xk,
               stride_wn, stride_wk,
               stride_ym, stride_yn,
               BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    mask_m = offs_m < M
    mask_n = offs_n < N

    x_ptrs = x_ptr + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk
    w_ptrs = w_ptr + offs_n[None, :] * stride_wn + offs_k[:, None] * stride_wk

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _ in range(0, tl.cdiv(K, BLOCK_K)):
        kmask = offs_k < K
        x = tl.load(x_ptrs, mask=mask_m[:, None] & kmask[None, :], other=0.0)
        w = tl.load(w_ptrs, mask=mask_n[None, :] & kmask[:, None], other=0.0)
        acc = tl.dot(x, w, acc)
        x_ptrs += BLOCK_K * stride_xk
        w_ptrs += BLOCK_K * stride_wk

    b = tl.load(b_ptr + offs_n, mask=mask_n, other=0.0)
    acc = acc + b[None, :]
    acc = tl.maximum(acc, 0.0)  # ReLU

    y_ptrs = y_ptr + offs_m[:, None] * stride_ym + offs_n[None, :] * stride_yn
    tl.store(y_ptrs, acc.to(y_ptr.dtype.element_ty), mask=mask_m[:, None] & mask_n[None, :])


@triton.jit
def _row_softmax_relu(y_ptr, out_ptr,
                      M, N,
                      stride_ym, stride_yn,
                      BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    offs_n = tl.arange(0, BLOCK_N)
    mask_n = offs_n < N

    y = tl.load(y_ptr + row * stride_ym + offs_n * stride_yn, mask=mask_n, other=float('-inf'))
    y = tl.maximum(y, 0.0)  # ReLU (idempotent with fused relu; safe)

    m = tl.max(y, axis=0)
    e = tl.exp(y - m)
    s = tl.sum(e, axis=0)
    p = e / s
    p = tl.minimum(tl.maximum(p, -1.0), 1.0)  # Hardtanh to [-1, 1]

    tl.store(out_ptr + row * stride_ym + offs_n * stride_yn,
             p.to(out_ptr.dtype.element_ty), mask=mask_n)


@triton.jit
def _gemm(x_ptr, w_ptr, b_ptr, y_ptr,
          M, N, K,
          stride_xm, stride_xk,
          stride_wn, stride_wk,
          stride_ym, stride_yn,
          BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    mask_m = offs_m < M
    mask_n = offs_n < N

    x_ptrs = x_ptr + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk
    w_ptrs = w_ptr + offs_n[None, :] * stride_wn + offs_k[:, None] * stride_wk

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _ in range(0, tl.cdiv(K, BLOCK_K)):
        kmask = offs_k < K
        x = tl.load(x_ptrs, mask=mask_m[:, None] & kmask[None, :], other=0.0)
        w = tl.load(w_ptrs, mask=mask_n[None, :] & kmask[:, None], other=0.0)
        acc = tl.dot(x, w, acc)
        x_ptrs += BLOCK_K * stride_xk
        w_ptrs += BLOCK_K * stride_wk

    b = tl.load(b_ptr + offs_n, mask=mask_n, other=0.0)
    acc = acc + b[None, :]

    y_ptrs = y_ptr + offs_m[:, None] * stride_ym + offs_n[None, :] * stride_yn
    tl.store(y_ptrs, acc.to(y_ptr.dtype.element_ty), mask=mask_m[:, None] & mask_n[None, :])


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes):
        super().__init__()
        # Keep the reference's Linear layers so the module exposes the same
        # parameters/buffers (needed for .npu() and state_dict). The actual
        # forward computation is carried out by Triton kernels below.
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, num_classes)
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_classes = num_classes

    def forward(self, x):
        M, K = x.shape
        N = self.hidden_size
        C = self.num_classes

        x = x.contiguous()
        w1 = self.fc1.weight.contiguous()
        b1 = self.fc1.bias.contiguous()
        w2 = self.fc2.weight.contiguous()
        b2 = self.fc2.bias.contiguous()

        # fc1 + ReLU
        h = torch.empty((M, N), dtype=x.dtype, device=x.device)
        BM, BN, BK = 16, 64, 32
        grid1 = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _gemm_relu[grid1](x, w1, b1, h, M, N, K,
                          x.stride(0), x.stride(1),
                          w1.stride(0), w1.stride(1),
                          h.stride(0), h.stride(1),
                          BLOCK_M=BM, BLOCK_N=BN, BLOCK_K=BK)

        # Softmax over dim=1 + Hardtanh
        p = torch.empty((M, N), dtype=x.dtype, device=x.device)
        BN_s = triton.next_power_of_2(N)
        _row_softmax_relu[(M,)](h, p, M, N,
                                h.stride(0), h.stride(1),
                                BLOCK_N=BN_s)

        # fc2
        out = torch.empty((M, C), dtype=x.dtype, device=x.device)
        BM2, BN2, BK2 = 16, 16, 32
        grid2 = (triton.cdiv(M, BM2), triton.cdiv(C, BN2))
        _gemm[grid2](p, w2, b2, out, M, C, N,
                     p.stride(0), p.stride(1),
                     w2.stride(0), w2.stride(1),
                     out.stride(0), out.stride(1),
                     BLOCK_M=BM2, BLOCK_N=BN2, BLOCK_K=BK2)
        return out
