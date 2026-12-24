import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_kernel(A, W1, B1, W2, B2, C,
                  M, K1, N1,
                  N2: tl.constexpr,
                  BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # row-major linear: out[m, n] = sum_k in[m, k] * W[n, k] + bias[n]
    pid = tl.program_id(0)
    rm = pid * BM + tl.arange(0, BM)
    rn = tl.arange(0, BN)
    rk = tl.arange(0, BK)
    m_mask = rm < M

    # ---- fc1: (M, K1) @ (N1, K1)^T + b1 -> (M, N1) ----
    a1 = A + rm[:, None] * K1 + rk[None, :]
    b1 = W1 + rn[None, :] * K1 + rk[:, None]
    h = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, tl.cdiv(K1, BK)):
        a = tl.load(a1, mask=m_mask[:, None], other=0.0)
        b = tl.load(b1)
        h += tl.dot(a, b)
        a1 += BK
        b1 += BK * K1
    h += tl.load(B1 + rn)[None, :]

    # ---- ReLU -> Softmax(dim=1) -> Hardtanh (bitwise fp32, CANN-style) ----
    h = tl.maximum(h, 0.0)
    mx = tl.max(h, axis=1)
    e = tl.exp(h - mx[:, None])
    s = tl.sum(e, axis=1)
    p = e / s[:, None]
    p = tl.minimum(tl.maximum(p, -1.0), 1.0)

    # ---- fc2: (M, N1) @ (N2, N1)^T + b2 -> (M, N2) ----
    rn2 = tl.arange(0, N2)
    rk2 = tl.arange(0, N1)
    a2 = p
    b2 = W2 + rn2[None, :] * N1 + rk2[:, None]
    out = tl.zeros((BM, N2), dtype=tl.float32)
    for _ in range(0, tl.cdiv(N1, BK)):
        b = tl.load(b2)
        out += tl.dot(a2, b)
        b2 += BK * N1
    out += tl.load(B2 + rn2)[None, :]

    tl.store(C + rm[:, None] * N2 + rn2[None, :], out, mask=m_mask[:, None])


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_classes = num_classes
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        M, K1 = x.shape
        N1 = self.hidden_size
        N2 = self.num_classes
        x = x.contiguous()
        w1 = self.fc1.weight.contiguous()      # (N1, K1)
        b1 = self.fc1.bias.contiguous()        # (N1,)
        w2 = self.fc2.weight.contiguous()      # (N2, N1)
        b2 = self.fc2.bias.contiguous()        # (N2,)
        out = torch.empty((M, N2), dtype=x.dtype, device=x.device)
        _fused_kernel[(triton.cdiv(M, 16),)](
            x, w1, b1, w2, b2, out,
            M, K1, N1,
            N2=N2,
            BM=16, BN=N1, BK=16)
        return out
