import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_relu_kernel(X, W1, B1, Y, M, N, K,
                         BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    pid = tl.program_id(0)
    num_n = N // BLOCK_N
    pid_m = pid // num_n
    pid_n = pid % num_n

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    m_mask = offs_m < M

    x_ptrs = X + (offs_m[:, None] * K) + offs_k[None, :]
    w_ptrs = W1 + (offs_k[:, None] * N) + offs_n[None, :]

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, K, BLOCK_K):
        x = tl.load(x_ptrs, mask=m_mask[:, None], other=0.0)
        w = tl.load(w_ptrs)
        acc += tl.dot(x, w)
        x_ptrs += BLOCK_K
        w_ptrs += BLOCK_K * N

    b = tl.load(B1 + offs_n)
    y = acc + b[None, :]
    y = tl.maximum(y, 0.0)

    y_ptrs = Y + (offs_m[:, None] * N) + offs_n[None, :]
    tl.store(y_ptrs, y.to(Y.dtype.element_ty), mask=m_mask[:, None])


@triton.jit
def _linear_clamp_kernel(Y, W2, B2, Out, M, N, K,
                         clamp_min, clamp_max,
                         BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    pid = tl.program_id(0)
    num_n = N // BLOCK_N
    pid_m = pid // num_n
    pid_n = pid % num_n

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    m_mask = offs_m < M

    x_ptrs = Y + (offs_m[:, None] * K) + offs_k[None, :]
    w_ptrs = W2 + (offs_k[:, None] * N) + offs_n[None, :]

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, K, BLOCK_K):
        x = tl.load(x_ptrs, mask=m_mask[:, None], other=0.0)
        w = tl.load(w_ptrs)
        acc += tl.dot(x, w)
        x_ptrs += BLOCK_K
        w_ptrs += BLOCK_K * N

    b = tl.load(B2 + offs_n)
    y = acc + b[None, :]
    y = tl.minimum(tl.maximum(y, clamp_min), clamp_max)

    y_ptrs = Out + (offs_m[:, None] * N) + offs_n[None, :]
    tl.store(y_ptrs, y.to(Out.dtype.element_ty), mask=m_mask[:, None])


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, clamp_min, clamp_max, module_dict):
        super().__init__()
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max
        self.module_dict = module_dict

    def forward(self, x):
        x = x.contiguous()
        M = x.shape[0]
        in_f = x.shape[1]

        linear1 = self.module_dict["linear1"]
        linear2 = self.module_dict["linear2"]
        w1 = linear1.weight.contiguous()
        b1 = linear1.bias.contiguous()
        w2 = linear2.weight.contiguous()
        b2 = linear2.bias.contiguous()

        out_f = w1.shape[0]
        y = torch.empty((M, out_f), device=x.device, dtype=x.dtype)
        out = torch.empty((M, in_f), device=x.device, dtype=x.dtype)

        BLOCK_M = 64
        BLOCK_N = 64
        BLOCK_K = 32
        grid1 = (M // BLOCK_M) * (out_f // BLOCK_N)
        _linear_relu_kernel[(grid1, 1, 1)](
            x, w1, b1, y, M, out_f, in_f,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        )

        grid2 = (M // BLOCK_M) * (in_f // BLOCK_N)
        _linear_clamp_kernel[(grid2, 1, 1)](
            y, w2, b2, out, M, in_f, out_f,
            self.clamp_min, self.clamp_max,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        )
        return out
