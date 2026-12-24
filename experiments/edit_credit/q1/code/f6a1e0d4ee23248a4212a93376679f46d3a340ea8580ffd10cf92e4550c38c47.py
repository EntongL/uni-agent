import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fc1_sigmoid_kernel(x_ptr, w1_ptr, b1_ptr, s1_ptr,
                        M, K1,
                        BLOCK_M: tl.constexpr, BLOCK_N1: tl.constexpr, BLOCK_K: tl.constexpr):
    # s1[M, BLOCK_N1] = sigmoid(x[M,K1] @ w1[BLOCK_N1,K1].T + b1[BLOCK_N1])
    pid_m = tl.program_id(0)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_m = offs_m < M
    offs_n = tl.arange(0, BLOCK_N1)

    acc = tl.zeros((BLOCK_M, BLOCK_N1), dtype=tl.float32)
    for k in range(0, K1, BLOCK_K):
        offs_k = k + tl.arange(0, BLOCK_K)
        mask_k = offs_k < K1
        x = tl.load(x_ptr + offs_m[:, None] * K1 + offs_k[None, :],
                    mask=mask_m[:, None] & mask_k[None, :], other=0.0)
        w1 = tl.load(w1_ptr + offs_n[None, :] * K1 + offs_k[:, None],
                     mask=mask_k[:, None], other=0.0)
        acc += tl.dot(x, w1)
    b1 = tl.load(b1_ptr + offs_n)
    s1 = tl.sigmoid(acc + b1[None, :])
    tl.store(s1_ptr + offs_m[:, None] * BLOCK_N1 + offs_n[None, :],
             s1.to(s1_ptr.dtype.element_ty), mask=mask_m[:, None])


@triton.jit
def _fc2_prod_kernel(s1_ptr, w2_ptr, b2_ptr, out_ptr,
                     M, N1,
                     BLOCK_M: tl.constexpr, BLOCK_N2: tl.constexpr, BLOCK_K: tl.constexpr):
    # h2 = s1 @ w2.T + b2; out[m] = prod_i sigmoid(h2[m,i])
    pid_m = tl.program_id(0)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_m = offs_m < M
    offs_n = tl.arange(0, BLOCK_N2)

    acc = tl.zeros((BLOCK_M, BLOCK_N2), dtype=tl.float32)
    for k in range(0, N1, BLOCK_K):
        offs_k = k + tl.arange(0, BLOCK_K)
        mask_k = offs_k < N1
        a = tl.load(s1_ptr + offs_m[:, None] * N1 + offs_k[None, :],
                    mask=mask_m[:, None] & mask_k[None, :], other=0.0)
        w2 = tl.load(w2_ptr + offs_n[None, :] * N1 + offs_k[:, None],
                     mask=mask_k[:, None], other=0.0)
        acc += tl.dot(a, w2)
    b2 = tl.load(b2_ptr + offs_n)
    h2 = acc + b2[None, :]
    s = tl.sigmoid(h2)
    log_sum = tl.sum(tl.log(s + 1e-30), axis=1)
    prod = tl.exp(log_sum)
    tl.store(out_ptr + offs_m, prod.to(out_ptr.dtype.element_ty), mask=mask_m)


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(ModelNew, self).__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        x = x.contiguous()
        M = x.shape[0]
        K1 = self.input_size
        N1 = self.hidden_size
        N2 = self.output_size
        dev = x.device

        s1 = torch.empty((M, N1), device=dev, dtype=x.dtype)
        out = torch.empty((M,), device=dev, dtype=x.dtype)

        BM, BK = 64, 32
        _fc1_sigmoid_kernel[(triton.cdiv(M, BM),)](
            x, self.fc1.weight, self.fc1.bias, s1,
            M, K1,
            BLOCK_M=BM, BLOCK_N1=N1, BLOCK_K=BK,
            num_warps=4,
        )
        _fc2_prod_kernel[(triton.cdiv(M, BM),)](
            s1, self.fc2.weight, self.fc2.bias, out,
            M, N1,
            BLOCK_M=BM, BLOCK_N2=N2, BLOCK_K=BK,
            num_warps=4,
        )
        return out
