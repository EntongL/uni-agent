import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_two_linear_relu_any_and(
    X, W1, B1, W2, B2, Out,
    M, N1, N2, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    m_mask = offs_m < M
    k_mask = offs_k < K

    # ---- fc1 + relu : x1[BM,BN] = relu(x @ W1^T + b1) ----
    a_ptrs = X + offs_m[:, None] * K + offs_k[None, :]
    b1_ptrs = W1 + offs_n[None, :] * K + offs_k[:, None]
    acc = tl.zeros((BM, BN), dtype=X.dtype.element_ty)
    for _ in range(K // BK):
        a = tl.load(a_ptrs, mask=m_mask[:, None] & k_mask[None, :], other=0.0)
        b = tl.load(b1_ptrs, mask=k_mask[:, None], other=0.0)
        acc = tl.dot(a, b, acc)
        a_ptrs += BK
        b1_ptrs += BK
    acc += tl.load(B1 + offs_n)[None, :]
    x1 = tl.maximum(acc, 0.0)

    # ---- fc2 + relu : x2[BM,BN] = relu(x1 @ W2^T + b2) ----
    b2_ptrs = W2 + offs_n[None, :] * N1 + offs_k[:, None]
    n1_mask = offs_k < N1
    acc2 = tl.zeros((BM, BN), dtype=X.dtype.element_ty)
    for _ in range(N1 // BK):
        b2 = tl.load(b2_ptrs, mask=n1_mask[:, None], other=0.0)
        acc2 = tl.dot(x1, b2, acc2)
        b2_ptrs += BK
    acc2 += tl.load(B2 + offs_n)[None, :]
    x2 = tl.maximum(acc2, 0.0)

    anyrow = tl.max((x2 > 0.0).to(tl.int1), 1)
    res = (anyrow[:, None] != 0) & (x2 > 0.0)
    out_ptrs = Out + offs_m[:, None] * N2 + offs_n[None, :]
    tl.store(out_ptrs, res, mask=m_mask[:, None])


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.input_size = input_size
        self.hidden_size = hidden_size

    def forward(self, x):
        w1 = self.fc1.weight
        b1 = self.fc1.bias
        w2 = self.fc2.weight
        b2 = self.fc2.bias
        K = self.input_size
        N1 = self.hidden_size
        N2 = self.hidden_size
        x = x.contiguous()
        M = x.shape[0]
        out = torch.empty((M, N2), dtype=torch.bool, device=x.device)
        BM = 64
        BN = 64
        BK = 128
        _fused_two_linear_relu_any_and[(triton.cdiv(M, BM),)](
            x, w1, b1, w2, b2, out,
            M, N1, N2, K,
            BM=BM, BN=BN, BK=BK,
        )
        return out
