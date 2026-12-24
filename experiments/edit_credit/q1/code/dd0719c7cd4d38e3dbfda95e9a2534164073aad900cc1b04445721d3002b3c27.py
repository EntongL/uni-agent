import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_softmax_clamp_linear(x_ptr, w_ptr, b_ptr, out_ptr,
                                M: tl.constexpr, in_dim: tl.constexpr, out_dim,
                                BLOCK_N: tl.constexpr):
    # Fused softmax(x, dim=1) -> clamp(min=0.0) -> Linear(1024, out_dim) in ONE kernel.
    # One program computes all M rows (M fits, e.g. 64) and loops over the
    # out_dim columns in one linear loop. No grid wrapping / min().
    offs_m = tl.arange(0, M)
    offs_k = tl.arange(0, in_dim)

    # --- softmax over in_dim (row-wise) + clamp(min=0.0) ---
    x = tl.load(x_ptr + offs_m[:, None] * in_dim + offs_k[None, :])  # [M, in_dim]
    xmax = tl.max(x, 1)                                              # [M]
    e = tl.exp(x - xmax[:, None])
    denom = tl.sum(e, 1)
    denom = tl.where(denom == 0.0, 1.0, denom)
    p = e / denom[:, None]
    p = tl.maximum(p, 0.0)                                           # clamp(min=0.0)

    # --- Linear: out[m, n] = sum_k p[m, k] * w[n, k] + b[n] ---
    for n0 in range(0, out_dim, BLOCK_N):
        offs_n = n0 + tl.arange(0, BLOCK_N)
        w = tl.load(w_ptr + offs_n[:, None] * in_dim + offs_k[None, :])  # [BLOCK_N, in_dim]
        acc = tl.dot(p, tl.trans(w))                                    # [M, BLOCK_N]
        bias = tl.load(b_ptr + offs_n)                                  # [BLOCK_N]
        acc = acc + bias[None, :]
        tl.store(out_ptr + offs_m[:, None] * out_dim + offs_n[None, :], acc)


class ModelNew(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.fc = nn.Linear(1024, num_classes)

    def forward(self, x):
        w = self.fc.weight
        b = self.fc.bias
        M = x.shape[0]
        in_dim = x.shape[1]
        out_dim = w.shape[0]

        out = torch.empty((M, out_dim), device=x.device, dtype=x.dtype)

        BLOCK_N = 64
        grid = (triton.cdiv(out_dim, BLOCK_N),)
        _fused_softmax_clamp_linear[grid](x, w, b, out, M, in_dim, out_dim,
                                          BLOCK_N=BLOCK_N)
        return out
