import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_kernel(X, W1, B1, W2, B2, Out,
                  M, K1, H, K2,
                  BM: tl.constexpr, BK1: tl.constexpr, BK2: tl.constexpr):
    # Single program computes the whole thing (small problem).
    # h1 = clip(relu(x @ W1^T + b1), 0, 1)   shape (M, H)
    # h2 = clip(relu(h1 @ W2^T + b2), 0, 1)  shape (M, K2)
    # out = cat(h2, h2, dim=1)               shape (M, 2*K2)

    offs_m = tl.arange(0, BM)
    m_mask = offs_m < M

    # --- layer1: h1 (M, H) ---
    h1 = tl.zeros((BM, H), dtype=tl.float32)
    for k0 in range(0, K1, BK1):
        offs_k = k0 + tl.arange(0, BK1)
        k_mask = offs_k < K1
        x = tl.load(X + offs_m[:, None] * K1 + offs_k[None, :],
                    mask=m_mask[:, None] & k_mask[None, :], other=0.0)
        w1 = tl.load(W1 + tl.arange(0, H)[None, :] * K1 + offs_k[:, None],
                     mask=k_mask[:, None], other=0.0)
        h1 += tl.dot(x, w1)
    b1 = tl.load(B1 + tl.arange(0, H))
    h1 = tl.minimum(tl.maximum(h1 + b1[None, :], 0.0), 1.0)

    # --- layer2: h2 (M, K2) ---
    offs_n = tl.arange(0, K2)
    h2 = tl.zeros((BM, K2), dtype=tl.float32)
    for k0 in range(0, H, BK2):
        offs_k = k0 + tl.arange(0, BK2)
        k_mask = offs_k < H
        a = tl.load(h1 + offs_m[:, None] * H + offs_k[None, :],
                    mask=m_mask[:, None] & k_mask[None, :], other=0.0)
        w2 = tl.load(W2 + offs_n[None, :] * H + offs_k[:, None],
                     mask=k_mask[:, None], other=0.0)
        h2 += tl.dot(a, w2)
    b2 = tl.load(B2 + offs_n)
    h2 = tl.minimum(tl.maximum(h2 + b2[None, :], 0.0), 1.0)

    # --- cat ---
    tl.store(Out + offs_m[:, None] * (2 * K2) + offs_n[None, :], h2,
             mask=m_mask[:, None])
    tl.store(Out + offs_m[:, None] * (2 * K2) + K2 + offs_n[None, :], h2,
             mask=m_mask[:, None])


class ModelNew(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super(ModelNew, self).__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.layer1 = nn.Linear(input_dim, hidden_dim)
        self.layer2 = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        x = x.contiguous()
        M = x.shape[0]
        out = torch.empty((M, 2 * self.output_dim), device=x.device, dtype=torch.float32)

        w1 = self.layer1.weight
        b1 = self.layer1.bias
        w2 = self.layer2.weight
        b2 = self.layer2.bias

        BM = 64
        _fused_kernel[(1,)](x, w1, b1, w2, b2, out,
                            M, self.input_dim, self.hidden_dim, self.output_dim,
                            BM=BM, BK1=32, BK2=32)
        return out
