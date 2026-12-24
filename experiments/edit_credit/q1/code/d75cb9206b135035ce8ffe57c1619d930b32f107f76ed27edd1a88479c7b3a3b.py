import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _addmm_kernel(
    X, W, Bias, Out,
    M, N, K,
    stride_xm, stride_xk,
    stride_wn, stride_wk,
    stride_om, stride_on,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(0)
    num_n = tl.cdiv(N, BLOCK_N)
    pid_m = pid // num_n
    pid_n = pid % num_n

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    m_mask = offs_m < M
    n_mask = offs_n < N

    # A = x [M, K]; B = W^T [K, N]  (W stored as [N, K])
    x_ptrs = X + (offs_m[:, None] * stride_xm) + (offs_k[None, :] * stride_xk)
    w_ptrs = W + (offs_k[:, None] * stride_wk) + (offs_n[None, :] * stride_wn)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_K)):
        k_mask = offs_k < K
        a = tl.load(x_ptrs, mask=m_mask[:, None] & k_mask[None, :], other=0.0)
        b = tl.load(w_ptrs, mask=k_mask[:, None] & n_mask[None, :], other=0.0)
        acc += tl.dot(a, b)
        x_ptrs += BLOCK_K * stride_xk
        w_ptrs += BLOCK_K * stride_wk

    bias = tl.load(Bias + offs_n, mask=n_mask, other=0.0).to(tl.float32)
    acc = acc + bias[None, :]

    out_ptrs = Out + (offs_m[:, None] * stride_om) + (offs_n[None, :] * stride_on)
    tl.store(out_ptrs, acc.to(Out.dtype.element_ty), mask=m_mask[:, None] & n_mask[None, :])


@triton.jit
def _pool_kernel(
    H, Out,
    M, N, P,
    stride_hm, stride_hn,
    stride_om, stride_on,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(0)
    num_n = tl.cdiv(P, BLOCK_N)
    pid_m = pid // num_n
    pid_n = pid % num_n

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_p = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    m_mask = offs_m < M
    p_mask = offs_p < P

    # Pool the N axis (length 256) down to P (length 64): scale = N / P
    scale = N / P
    lo = (offs_p * scale).to(tl.int32)
    hi = ((offs_p + 1) * scale).to(tl.int32)

    # Per output-column window bounds, shape (BLOCK_N,)
    lof = tl.maximum(lo, 0)
    hif = tl.minimum(hi, N)
    cnt = (hif - lof).to(tl.float32)
    cnt = tl.where(cnt > 0, cnt, 1.0)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(N, BLOCK_K)):
        offs_k = k * BLOCK_K + tl.arange(0, BLOCK_K)
        kmask = offs_k < N
        hv = tl.load(H + offs_m[:, None] * stride_hm + offs_k[None, :] * stride_hn,
                     mask=m_mask[:, None] & kmask[None, :], other=0.0).to(tl.float32)
        inb = (offs_k[None, :] >= lo[:, None]) & (offs_k[None, :] < hi[:, None])
        acc += tl.sum(hv * inb.to(tl.float32), axis=1)

    acc = acc / cnt[None, :]

    out_ptrs = Out + (offs_m[:, None] * stride_om) + (offs_p[None, :] * stride_on)
    tl.store(out_ptrs, acc.to(Out.dtype.element_ty), mask=m_mask[:, None] & p_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, output_size, pool_kernel_size):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.pool_kernel_size = pool_kernel_size
        self.weight = nn.Parameter(torch.randn(hidden_size, input_size))
        self.bias = nn.Parameter(torch.randn(hidden_size))

    def forward(self, x, mat):
        M = x.shape[0]
        N = self.weight.shape[0]
        K = self.weight.shape[1]
        P = self.output_size

        h = torch.empty((M, N), device=x.device, dtype=x.dtype)
        BLOCK_M, BLOCK_N, BLOCK_K = 64, 64, 32
        grid = (triton.cdiv(M, BLOCK_M) * triton.cdiv(N, BLOCK_N),)
        _addmm_kernel[grid](
            x, self.weight, self.bias, h,
            M, N, K,
            x.stride(0), x.stride(1),
            self.weight.stride(0), self.weight.stride(1),
            h.stride(0), h.stride(1),
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        )

        out = torch.empty((M, P), device=x.device, dtype=x.dtype)
        PB_M, PB_N, PB_K = 64, 64, 32
        pgrid = (triton.cdiv(M, PB_M) * triton.cdiv(P, PB_N),)
        _pool_kernel[pgrid](
            h, out,
            M, N, P,
            h.stride(0), h.stride(1),
            out.stride(0), out.stride(1),
            BLOCK_M=PB_M, BLOCK_N=PB_N, BLOCK_K=PB_K,
        )
        return out
