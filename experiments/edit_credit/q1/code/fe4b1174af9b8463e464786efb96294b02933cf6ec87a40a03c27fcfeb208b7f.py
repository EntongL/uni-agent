import torch
import triton
import triton.language as tl


@triton.jit
def _linear_kernel(x_ptr, w_ptr, b_ptr, out_ptr,
                   M, N, K,
                   stride_xm, stride_xk,
                   stride_wn, stride_wk,
                   BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    m_mask = offs_m < M
    n_mask = offs_n < N

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        k_mask = (k0 + offs_k) < K
        x_ptrs = x_ptr + (offs_m[:, None] * stride_xm) + (k0 + offs_k)[None, :] * stride_xk
        w_ptrs = w_ptr + (offs_n[None, :] * stride_wn) + (k0 + offs_k)[:, None] * stride_wk
        x = tl.load(x_ptrs, mask=m_mask[:, None] & k_mask[None, :], other=0.0).to(tl.float32)
        w = tl.load(w_ptrs, mask=n_mask[None, :] & k_mask[:, None], other=0.0).to(tl.float32)
        acc += tl.dot(x, w)

    b = tl.load(b_ptr + offs_n, mask=n_mask, other=0.0).to(tl.float32)
    acc += b[None, :]

    out_ptrs = out_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, acc,
             mask=m_mask[:, None] & n_mask[None, :])


@triton.jit
def _selu_threshold_kernel(x_ptr,
                           N,
                           BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    # SELU
    alpha: tl.constexpr = 1.6732632423543772
    scale: tl.constexpr = 1.0507009873554805
    selu = tl.where(x > 0, scale * x, alpha * scale * (tl.exp(x) - 1))
    # Threshold(0.0, 0.0): keep positive, zero out the rest
    y = tl.where(selu > 0, selu, 0.0)
    tl.store(x_ptr + offs, y, mask=mask)


@triton.jit
def _linear_kernel2(x_ptr, w_ptr, b_ptr, out_ptr,
                    M, N, K,
                    stride_xm, stride_xk,
                    stride_wn, stride_wk,
                    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    m_mask = offs_m < M
    n_mask = offs_n < N

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        k_mask = (k0 + offs_k) < K
        x_ptrs = x_ptr + (offs_m[:, None] * stride_xm) + (k0 + offs_k)[None, :] * stride_xk
        w_ptrs = w_ptr + (offs_n[None, :] * stride_wn) + (k0 + offs_k)[:, None] * stride_wk
        x = tl.load(x_ptrs, mask=m_mask[:, None] & k_mask[None, :], other=0.0).to(tl.float32)
        w = tl.load(w_ptrs, mask=n_mask[None, :] & k_mask[:, None], other=0.0).to(tl.float32)
        acc += tl.dot(x, w)

    b = tl.load(b_ptr + offs_n, mask=n_mask, other=0.0).to(tl.float32)
    acc += b[None, :]

    out_ptrs = out_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, acc,
             mask=m_mask[:, None] & n_mask[None, :])


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.fc1 = torch.nn.Linear(input_size, hidden_size)
        self.fc2 = torch.nn.Linear(hidden_size, output_size)

    def forward(self, x):
        M = x.shape[0]
        K1 = self.input_size
        N1 = self.hidden_size
        K2 = self.hidden_size
        N2 = self.output_size

        x = x.contiguous().to(torch.float32)
        w1 = self.fc1.weight
        b1 = self.fc1.bias
        w2 = self.fc2.weight
        b2 = self.fc2.bias

        h = torch.empty((M, N1), dtype=torch.float32, device=x.device)
        BM = 16
        BN = 16
        BK = 16
        grid1 = (triton.cdiv(M, BM), triton.cdiv(N1, BN))
        _linear_kernel[grid1](
            x, w1, b1, h,
            M, N1, K1,
            x.stride(0), x.stride(1),
            w1.stride(0), w1.stride(1),
            BLOCK_M=BM, BLOCK_N=BN, BLOCK_K=BK,
        )

        # SELU + Threshold in-place on h
        Ntot = M * N1
        B = 256
        _selu_threshold_kernel[(triton.cdiv(Ntot, B),)](
            h, Ntot, BLOCK=B,
        )

        out = torch.empty((M, N2), dtype=torch.float32, device=x.device)
        grid2 = (triton.cdiv(M, BM), triton.cdiv(N2, BN))
        _linear_kernel2[grid2](
            h, w2, b2, out,
            M, N2, K2,
            h.stride(0), h.stride(1),
            w2.stride(0), w2.stride(1),
            BLOCK_M=BM, BLOCK_N=BN, BLOCK_K=BK,
        )
        return out
