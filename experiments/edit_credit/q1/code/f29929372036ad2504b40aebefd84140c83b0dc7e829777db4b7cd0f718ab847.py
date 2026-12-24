import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_kernel(X, W1, B1, W2, B2, Out,
                  M,
                  K1: tl.constexpr,
                  H: tl.constexpr, K2: tl.constexpr,
                  BM: tl.constexpr, BK1: tl.constexpr,
                  HP: tl.constexpr):
    offs_m = tl.arange(0, BM)
    m_mask = offs_m < M

    # --- layer1: h1 (BM, HP) = X @ W1^T + B1, clipped to [0,1] ---
    h1 = tl.zeros((BM, HP), dtype=tl.float32)
    for k0 in range(0, K1, BK1):
        offs_k = k0 + tl.arange(0, BK1)
        k_mask = offs_k < K1
        x = tl.load(X + offs_m[:, None] * K1 + offs_k[None, :],
                    mask=m_mask[:, None] & k_mask[None, :], other=0.0)
        w1 = tl.load(W1 + tl.arange(0, HP)[None, :] * K1 + offs_k[:, None],
                     mask=(tl.arange(0, HP)[None, :] < H) & k_mask[:, None], other=0.0)
        h1 += tl.dot(x, w1)
    b1 = tl.load(B1 + tl.arange(0, HP), mask=tl.arange(0, HP) < H, other=0.0)
    h1 = tl.minimum(tl.maximum(h1 + b1[None, :], 0.0), 1.0)

    # --- layer2: h2[m, n] = sum_h h1[m, h] * W2[n, h] + B2[n], clipped ---
    offs_h = tl.arange(0, HP)
    h_mask = offs_h < H
    for n in range(0, K2):
        w2n = tl.load(W2 + n * H + offs_h, mask=h_mask, other=0.0)
        b2n = tl.load(B2 + n)
        h2n = tl.sum(h1 * w2n[None, :], axis=1) + b2n
        h2n = tl.minimum(tl.maximum(h2n, 0.0), 1.0)
        tl.store(Out + offs_m * (2 * K2) + n, h2n, mask=m_mask)
        tl.store(Out + offs_m * (2 * K2) + K2 + n, h2n, mask=m_mask)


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
        HP = triton.cdiv(self.hidden_dim, 16) * 16
        _fused_kernel[(1,)](x, w1, b1, w2, b2, out,
                            M,
                            K1=self.input_dim,
                            H=self.hidden_dim, K2=self.output_dim,
                            BM=BM, BK1=32, HP=HP)
        return out
