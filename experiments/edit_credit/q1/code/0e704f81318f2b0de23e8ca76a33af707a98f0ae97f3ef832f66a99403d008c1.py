import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_sigmoid_linear_prod_kernel(
    x_ptr, w1_ptr, b1_ptr, w2_ptr, b2_ptr, out_ptr,
    M, K1, K2,
    stride_xm, stride_xk,
    stride_w1n, stride_w1k,
    stride_w2n, stride_w2k,
    NUM_PROGS,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(0)
    num_m = tl.cdiv(M, BLOCK_M)
    num_n = tl.cdiv(K2, BLOCK_N)

    for tile in range(pid, num_m * num_n, NUM_PROGS):
        pid_m = tile % num_m
        pid_n = tile // num_m

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        m_mask = offs_m < M
        n_mask = offs_n < K2

        # ---- fc1: h1[m, j] = sigmoid(x[m, :] . w1[j, :] + b1[j]) ----
        h1 = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k in range(0, K1, BLOCK_K):
            offs_k = k + tl.arange(0, BLOCK_K)
            k_mask = offs_k < K1
            xv = tl.load(x_ptr + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk,
                         mask=m_mask[:, None] & k_mask[None, :], other=0.0)
            w1 = tl.load(w1_ptr + offs_n[:, None] * stride_w1n + offs_k[None, :] * stride_w1k,
                         mask=n_mask[:, None] & k_mask[None, :], other=0.0)
            h1 += tl.dot(xv, tl.trans(w1))
        b1 = tl.load(b1_ptr + offs_n, mask=n_mask, other=0.0).to(tl.float32)
        h1 = tl.sigmoid(h1 + b1[None, :])

        # ---- fc2: out[m] = prod_j sigmoid(h1[m, :] . w2[:, j] + b2[j]) ----
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k in range(0, K2, BLOCK_K):
            offs_k = k + tl.arange(0, BLOCK_K)
            k_mask = offs_k < K2
            w2 = tl.load(w2_ptr + offs_n[:, None] * stride_w2n + offs_k[None, :] * stride_w2k,
                         mask=n_mask[:, None] & k_mask[None, :], other=0.0)
            acc += tl.dot(h1, w2)
        b2 = tl.load(b2_ptr + offs_n, mask=n_mask, other=0.0).to(tl.float32)
        y = tl.sigmoid(acc + b2[None, :])
        prod = tl.exp(tl.sum(tl.log(y), axis=1))
        tl.store(out_ptr + offs_m, prod.to(out_ptr.dtype.element_ty), mask=m_mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(ModelNew, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, output_size)
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size

    def forward(self, x):
        w1, b1 = self.fc1.weight, self.fc1.bias
        w2, b2 = self.fc2.weight, self.fc2.bias
        M, K1 = x.shape
        K2 = w2.shape[0]
        out = torch.empty((M,), dtype=x.dtype, device=x.device)

        BLOCK_M = 32
        BLOCK_N = 32
        BLOCK_K = 16
        num_m = triton.cdiv(M, BLOCK_M)
        num_n = triton.cdiv(K2, BLOCK_N)
        NUM_PROGS = min(256, num_m * num_n)
        _fused_sigmoid_linear_prod_kernel[(NUM_PROGS,)](
            x, w1, b1, w2, b2, out,
            M, K1, K2,
            x.stride(0), x.stride(1),
            w1.stride(0), w1.stride(1),
            w2.stride(0), w2.stride(1),
            NUM_PROGS,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        )
        return out
