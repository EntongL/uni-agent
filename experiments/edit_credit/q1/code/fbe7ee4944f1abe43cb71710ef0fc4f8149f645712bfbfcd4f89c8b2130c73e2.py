import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_kernel(X, W1, B1, W2, B2, Out,
                  M,
                  K1: tl.constexpr,
                  H: tl.constexpr, K2: tl.constexpr,
                  BM: tl.constexpr,
                  HP: tl.constexpr, KP: tl.constexpr):
    offs_m = tl.arange(0, BM)
    m_mask = offs_m < M

    # --- layer1: h1[m, h] = sum_k x[m, k] * W1[h, k] + B1[h] ---
    offs_k = tl.arange(0, K1)
    x = tl.load(X + offs_m[:, None] * K1 + offs_k[None, :],
                mask=m_mask[:, None], other=0.0)
    w1 = tl.load(W1 + tl.arange(0, HP)[None, :] * K1 + offs_k[:, None],
                 mask=(tl.arange(0, HP)[None, :] < H), other=0.0)
    h1 = tl.sum(x[:, :, None] * w1[None, :, :], axis=1)
    b1 = tl.load(B1 + tl.arange(0, HP), mask=tl.arange(0, HP) < H, other=0.0)
    h1 = tl.minimum(tl.maximum(h1 + b1[None, :], 0.0), 1.0)

    # --- layer2: h2[m, n] = sum_h h1[m, h] * W2[n, h] + B2[n] ---
    offs_n = tl.arange(0, KP)
    w2 = tl.load(W2 + offs_n[None, :] * H + tl.arange(0, HP)[:, None],
                 mask=(tl.arange(0, HP)[:, None] < H) & (offs_n[None, :] < K2), other=0.0)
    b2 = tl.load(B2 + offs_n, mask=offs_n < K2, other=0.0)
    h2 = tl.sum(h1[:, :, None] * w2[None, :, :] + b2[None, :, None], axis=2)
    h2 = tl.minimum(tl.maximum(h2, 0.0), 1.0)

    # --- cat: write h2 (only K2 valid cols) twice ---
    store_mask = m_mask[:, None] & (offs_n[None, :] < K2)
    tl.store(Out + offs_m[:, None] * (2 * K2) + offs_n[None, :], h2,
             mask=store_mask)
    tl.store(Out + offs_m[:, None] * (2 * K2) + K2 + offs_n[None, :], h2,
             mask=store_mask)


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
        KP = triton.cdiv(self.output_dim, 16) * 16
        _fused_kernel[(1,)](x, w1, b1, w2, b2, out,
                            M,
                            K1=self.input_dim,
                            H=self.hidden_dim, K2=self.output_dim,
                            BM=BM, HP=HP, KP=KP)
        return out
