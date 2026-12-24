import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_kernel(A_ptr, B_ptr, C_ptr, M, N, K,
                   BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # C[M, N] = A[M, K] @ B[K, N] + bias (bias stored in last row of B)
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    mask_m = offs_m < M
    mask_n = offs_n < N
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    a_ptrs = A_ptr + offs_m[:, None] * K + offs_k[None, :]
    b_ptrs = B_ptr + offs_k[:, None] * N + offs_n[None, :]
    for _ in range(0, K, BK):
        a = tl.load(a_ptrs, mask=mask_m[:, None], other=0.0)
        b = tl.load(b_ptrs, mask=mask_n[None, :], other=0.0)
        acc += tl.dot(a, b)
        a_ptrs += BK
        b_ptrs += BK * N
    c_ptrs = C_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(c_ptrs, acc.to(C_ptr.dtype.element_ty),
             mask=mask_m[:, None] & mask_n[None, :])


@triton.jit
def _act_kernel(X_ptr, Y_ptr, total, BLOCK: tl.constexpr):
    # y = minimum(tan(x), 0.5)
    pid = tl.program_id(0)
    idx = pid * BLOCK + tl.arange(0, BLOCK)
    mask = idx < total
    x = tl.load(X_ptr + idx, mask=mask)
    y = tl.sin(x) / tl.cos(x)
    y = tl.minimum(y, 0.5)
    tl.store(Y_ptr + idx, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size):
        super(ModelNew, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, input_size)

    def forward(self, x):
        # fc1: h = x @ W1^T + b1
        x2 = x.contiguous()
        M, K1 = x2.shape
        N1 = self.fc1.weight.shape[0]
        W1 = self.fc1.weight.t().contiguous()  # [K1, N1]
        h = torch.empty((M, N1), device=x2.device, dtype=x2.dtype)
        BM, BN, BK = 32, 32, 32
        _linear_kernel[(triton.cdiv(M, BM), triton.cdiv(N1, BN))](
            x2, W1, h, M, N1, K1, BM=BM, BN=BN, BK=BK)
        h = h + self.fc1.bias

        # activation
        total = h.numel()
        act = torch.empty_like(h)
        BLOCK = 128
        _act_kernel[(triton.cdiv(total, BLOCK),)](h, act, total, BLOCK=BLOCK)

        # fc2: out = act @ W2^T + b2
        act2 = act.contiguous()
        N2 = self.fc2.weight.shape[0]
        W2 = self.fc2.weight.t().contiguous()  # [N1, N2]
        out = torch.empty((M, N2), device=x2.device, dtype=x2.dtype)
        _linear_kernel[(triton.cdiv(M, BM), triton.cdiv(N2, BN))](
            act2, W2, out, M, N2, N1, BM=BM, BN=BN, BK=BK)
        out = out + self.fc2.bias
        return out
