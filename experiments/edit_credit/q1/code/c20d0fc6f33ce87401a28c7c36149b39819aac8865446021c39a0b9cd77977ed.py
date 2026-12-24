import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------- Triton kernels ----------

@triton.jit
def _linear_relu_kernel(X, W, Bias, Out,
                         M, K, N,
                         BLOCK_M: tl.constexpr,
                         BLOCK_N: tl.constexpr,
                         BLOCK_K: tl.constexpr):
    # Out[M, N] = relu(X[M, K] @ W[N, K]^T + Bias[N])
    pid = tl.program_id(0)
    num_n = tl.cdiv(N, BLOCK_N)
    pid_m = pid // num_n
    pid_n = pid % num_n

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    m_mask = offs_m < M
    n_mask = offs_n < N

    x_ptrs = X + offs_m[:, None] * K
    w_ptrs = W + offs_n[:, None] * K  # W is [N, K]

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, K, BLOCK_K):
        k_offs = k + tl.arange(0, BLOCK_K)
        k_mask = k_offs < K
        x = tl.load(x_ptrs + k_offs[None, :], mask=m_mask[:, None] & k_mask[None, :], other=0.0)
        w = tl.load(w_ptrs + k_offs[:, None], mask=n_mask[:, None] & k_mask[:, None], other=0.0)
        acc += tl.dot(x, tl.trans(w))

    bias = tl.load(Bias + offs_n, mask=n_mask, other=0.0)
    acc += bias[None, :]
    acc = tl.maximum(acc, 0.0)  # relu

    out_ptrs = Out + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, acc, mask=m_mask[:, None] & n_mask[None, :])


@triton.jit
def _softmax_hardtanh_kernel(H, Out,
                             N,
                             BLOCK_N: tl.constexpr):
    # per-row softmax over N, then hardtanh clamp to [-1, 1]
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    x = tl.load(H + row * N + offs, mask=mask, other=-float('inf'))
    x = x - tl.max(x, axis=0)
    e = tl.exp(x)
    e = e / tl.sum(e, axis=0)
    e = tl.minimum(tl.maximum(e, -1.0), 1.0)  # hardtanh (default -1,1)
    tl.store(Out + row * N + offs, e, mask=mask)


@triton.jit
def _linear_kernel(X, W, Bias, Out,
                   M, K, N,
                   BLOCK_M: tl.constexpr,
                   BLOCK_N: tl.constexpr,
                   BLOCK_K: tl.constexpr):
    # Out[M, N] = X[M, K] @ W[N, K]^T + Bias[N]
    pid = tl.program_id(0)
    num_n = tl.cdiv(N, BLOCK_N)
    pid_m = pid // num_n
    pid_n = pid % num_n

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    m_mask = offs_m < M
    n_mask = offs_n < N

    x_ptrs = X + offs_m[:, None] * K
    w_ptrs = W + offs_n[:, None] * K

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, K, BLOCK_K):
        k_offs = k + tl.arange(0, BLOCK_K)
        k_mask = k_offs < K
        x = tl.load(x_ptrs + k_offs[None, :], mask=m_mask[:, None] & k_mask[None, :], other=0.0)
        w = tl.load(w_ptrs + k_offs[:, None], mask=n_mask[:, None] & k_mask[:, None], other=0.0)
        acc += tl.dot(x, tl.trans(w))

    bias = tl.load(Bias + offs_n, mask=n_mask, other=0.0)
    acc += bias[None, :]

    out_ptrs = Out + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, acc, mask=m_mask[:, None] & n_mask[None, :])


# ---------- Model ----------

class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes):
        super(ModelNew, self).__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_classes = num_classes
        self.w1 = torch.empty(input_size, hidden_size)
        self.b1 = torch.empty(hidden_size)
        self.w2 = torch.empty(hidden_size, num_classes)
        self.b2 = torch.empty(num_classes)
        with torch.no_grad():
            torch.nn.init.kaiming_uniform_(self.w1, a=5 ** 0.5)
            fan_in1 = input_size
            bound1 = (1 / fan_in1) ** 0.5
            torch.nn.init.uniform_(self.b1, -bound1, bound1)
            torch.nn.init.kaiming_uniform_(self.w2, a=5 ** 0.5)
            fan_in2 = hidden_size
            bound2 = (1 / fan_in2) ** 0.5
            torch.nn.init.uniform_(self.b2, -bound2, bound2)

    def forward(self, x):
        M = x.shape[0]
        K = self.input_size
        N1 = self.hidden_size
        N2 = self.num_classes

        dev = x.device
        w1 = self.w1.t().contiguous()  # [hidden, input] -> [N1, K]
        w2 = self.w2.t().contiguous()  # [num_classes, hidden] -> [N2, N1]

        h1 = torch.empty(M, N1, device=dev, dtype=torch.float32)
        h2 = torch.empty(M, N1, device=dev, dtype=torch.float32)
        out = torch.empty(M, N2, device=dev, dtype=torch.float32)

        BM = 16
        BN1 = 128
        BK = 32
        grid1 = (triton.cdiv(M, BM) * triton.cdiv(N1, BN1),)
        _linear_relu_kernel[grid1](x, w1, self.b1, h1, M, K, N1,
                                   BLOCK_M=BM, BLOCK_N=BN1, BLOCK_K=BK)

        BN_SM = 512
        _softmax_hardtanh_kernel[(M,)](h1, h2, N1, BLOCK_N=BN_SM)

        BM2 = 16
        BN2 = 32
        BK2 = 32
        grid2 = (triton.cdiv(M, BM2) * triton.cdiv(N2, BN2),)
        _linear_kernel[grid2](h2, w2, self.b2, out, M, N1, N2,
                              BLOCK_M=BM2, BLOCK_N=BN2, BLOCK_K=BK2)

        return out
