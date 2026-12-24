import torch
import torch.nn as nn
import triton
import triton.language as tl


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

    m_mask = offs_m < M
    n_mask = offs_n < N

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, K, BLOCK_K):
        offs_k = k + tl.arange(0, BLOCK_K)
        k_mask = offs_k < K
        # x tile: (BLOCK_M, BLOCK_K)
        x = tl.load(x_ptr + (offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk),
                    mask=m_mask[:, None] & k_mask[None, :], other=0.0).to(tl.float32)
        # w tile: (BLOCK_N, BLOCK_K)
        w = tl.load(w_ptr + (offs_n[:, None] * stride_wn + offs_k[None, :] * stride_wk),
                    mask=n_mask[:, None] & k_mask[None, :], other=0.0).to(tl.float32)
        # out[m, n] += sum_k x[m, k] * w[n, k]
        acc += tl.sum(x[:, :, None] * w[None, :, :], axis=1)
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

    m_mask = offs_m < M
    n_mask = offs_n < N

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, K, BLOCK_K):
        offs_k = k + tl.arange(0, BLOCK_K)
        k_mask = offs_k < K
        x = tl.load(x_ptr + (offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk),
                    mask=m_mask[:, None] & k_mask[None, :], other=0.0).to(tl.float32)
        w = tl.load(w_ptr + (offs_n[:, None] * stride_wn + offs_k[None, :] * stride_wk),
                    mask=n_mask[:, None] & k_mask[None, :], other=0.0).to(tl.float32)
        acc += tl.sum(x[:, :, None] * w[None, :, :], axis=1)
    bias = tl.load(b_ptr + offs_n, mask=n_mask, other=0.0).to(tl.float32)
    acc = acc + bias[None, :]
    y = tl.sigmoid(acc)
    # log-sum-exp style product over N, masking out-of-range columns to 1.0
    y = tl.where(n_mask[None, :], y, 1.0)
    logsum = tl.sum(tl.log(y), axis=1)
    prod = tl.exp(logsum)
    tl.store(out_ptr + offs_m, prod.to(out_ptr.dtype.element_ty), mask=m_mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(ModelNew, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, output_size)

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

        grid1 = (triton.cdiv(M, 32), triton.cdiv(H, 32))
        _linear_sigmoid_kernel[grid1](
            x, w1, b1, h1,
            M, H, K,
            x.stride(0), x.stride(1),
            w1.stride(0), w1.stride(1),
            BLOCK_M=32, BLOCK_N=32, BLOCK_K=64,
            num_warps=4,
        )

        grid2 = (triton.cdiv(M, 32), triton.cdiv(O, 1))
        _linear_sigmoid_prod_kernel[grid2](
            h1, w2, b2, out,
            M, O, H,
            h1.stride(0), h1.stride(1),
            w2.stride(0), w2.stride(1),
            BLOCK_M=32, BLOCK_N=1, BLOCK_K=32,
            num_warps=4,
        )
        return out
