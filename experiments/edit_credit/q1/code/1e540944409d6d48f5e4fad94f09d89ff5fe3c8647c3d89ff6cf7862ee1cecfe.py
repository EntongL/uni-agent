import torch
import torch.nn as nn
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
    for k in range(0, K, BLOCK_K):
        k_mask = (k + offs_k) < K
        x = tl.load(x_ptr + (offs_m[:, None] * stride_xm + (k + offs_k)[None, :] * stride_xk),
                    mask=m_mask[:, None] & k_mask[None, :], other=0.0)
        w = tl.load(w_ptr + (offs_n[:, None] * stride_wn + (k + offs_k)[None, :] * stride_wk),
                    mask=n_mask[:, None] & k_mask[None, :], other=0.0)
        acc += tl.dot(x, tl.trans(w))
    bias = tl.load(b_ptr + offs_n, mask=n_mask, other=0.0).to(tl.float32)
    acc = acc + bias[None, :]
    tl.store(out_ptr + offs_m[:, None] * N + offs_n[None, :],
             acc.to(out_ptr.dtype.element_ty),
             mask=m_mask[:, None] & n_mask[None, :])


@triton.jit
def _linear_sigmoid_kernel(x_ptr, w_ptr, b_ptr, out_ptr,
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
    for k in range(0, K, BLOCK_K):
        k_mask = (k + offs_k) < K
        x = tl.load(x_ptr + (offs_m[:, None] * stride_xm + (k + offs_k)[None, :] * stride_xk),
                    mask=m_mask[:, None] & k_mask[None, :], other=0.0)
        w = tl.load(w_ptr + (offs_n[:, None] * stride_wn + (k + offs_k)[None, :] * stride_wk),
                    mask=n_mask[:, None] & k_mask[None, :], other=0.0)
        acc += tl.dot(x, tl.trans(w))
    bias = tl.load(b_ptr + offs_n, mask=n_mask, other=0.0).to(tl.float32)
    acc = acc + bias[None, :]
    acc = tl.sigmoid(acc)
    tl.store(out_ptr + offs_m[:, None] * N + offs_n[None, :],
             acc.to(out_ptr.dtype.element_ty),
             mask=m_mask[:, None] & n_mask[None, :])


@triton.jit
def _linear_sigmoid_prod_kernel(x_ptr, w_ptr, b_ptr, out_ptr,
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
    for k in range(0, K, BLOCK_K):
        k_mask = (k + offs_k) < K
        x = tl.load(x_ptr + (offs_m[:, None] * stride_xm + (k + offs_k)[None, :] * stride_xk),
                    mask=m_mask[:, None] & k_mask[None, :], other=0.0)
        w = tl.load(w_ptr + (offs_n[:, None] * stride_wn + (k + offs_k)[None, :] * stride_wk),
                    mask=n_mask[:, None] & k_mask[None, :], other=0.0)
        acc += tl.dot(x, tl.trans(w))
    bias = tl.load(b_ptr + offs_n, mask=n_mask, other=0.0).to(tl.float32)
    acc = acc + bias[None, :]
    y = tl.sigmoid(acc)
    y = tl.where(n_mask[None, :], y, 1.0)
    logsum = tl.sum(tl.log(y), axis=1)
    prod = tl.exp(logsum)
    tl.store(out_ptr + offs_m, prod.to(out_ptr.dtype.element_ty), mask=m_mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(ModelNew, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, output_size)
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size

    def _block(self, dim, cap=128):
        b = triton.next_power_of_2(max(dim, 1))
        if b > cap:
            b = cap
        return b

    def forward(self, x):
        w1 = self.fc1.weight
        b1 = self.fc1.bias
        w2 = self.fc2.weight
        b2 = self.fc2.bias

        M, K = x.shape
        H = w1.shape[0]
        O = w2.shape[0]

        h1 = torch.empty((M, H), dtype=x.dtype, device=x.device)
        out = torch.empty((M,), dtype=x.dtype, device=x.device)

        BM1 = self._block(M)
        BN1 = self._block(H)
        BK1 = self._block(K)
        _linear_sigmoid_kernel[(triton.cdiv(M, BM1), triton.cdiv(H, BN1))](
            x, w1, b1, h1,
            M, H, K,
            x.stride(0), x.stride(1),
            w1.stride(0), w1.stride(1),
            BLOCK_M=BM1, BLOCK_N=BN1, BLOCK_K=BK1,
        )

        BM2 = self._block(M)
        BN2 = self._block(O)
        BK2 = self._block(H)
        _linear_sigmoid_prod_kernel[(triton.cdiv(M, BM2), triton.cdiv(O, BN2))](
            h1, w2, b2, out,
            M, O, H,
            h1.stride(0), h1.stride(1),
            w2.stride(0), w2.stride(1),
            BLOCK_M=BM2, BLOCK_N=BN2, BLOCK_K=BK2,
        )
        return out
