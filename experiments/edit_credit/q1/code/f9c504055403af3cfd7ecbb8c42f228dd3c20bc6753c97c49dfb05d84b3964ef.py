import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused(x_ptr, w_ptr, b_ptr, out_ptr,
           M: tl.constexpr, in_dim: tl.constexpr, out_dim,
           BLOCK_K: tl.constexpr, BLOCK_N: tl.constexpr):
    # Single fused kernel: softmax(x, dim=1) -> clamp(min=0.0) -> Linear(1024, out_dim).
    # One program computes all M rows; in_dim is reduced in BLOCK_K chunks
    # (never held live at full width); out_dim is tiled in BLOCK_N in one loop.
    offs_m = tl.arange(0, M)

    # --- softmax over in_dim (row-wise) + clamp(min=0.0) ---
    xmax = tl.full((M,), float("-inf"), dtype=x_ptr.dtype.element_ty)
    for k0 in range(0, in_dim, BLOCK_K):
        k = k0 + tl.arange(0, BLOCK_K)
        x = tl.load(x_ptr + offs_m[:, None] * in_dim + k[None, :])  # [M, BLOCK_K]
        xmax = tl.maximum(xmax, tl.max(x, 1))                       # [M]

    ssum = tl.zeros((M,), dtype=x_ptr.dtype.element_ty)
    for k0 in range(0, in_dim, BLOCK_K):
        k = k0 + tl.arange(0, BLOCK_K)
        x = tl.load(x_ptr + offs_m[:, None] * in_dim + k[None, :])  # [M, BLOCK_K]
        ssum += tl.sum(tl.exp(x - xmax[:, None]), 1)
    ssum = tl.where(ssum == 0.0, 1.0, ssum)

    # --- Linear: out[m, n] = sum_k p[m, k] * w[n, k] + b[n] ---
    for n0 in range(0, out_dim, BLOCK_N):
        offs_n = n0 + tl.arange(0, BLOCK_N)
        bias = tl.load(b_ptr + offs_n)                              # [BLOCK_N]
        acc = tl.full((M, BLOCK_N), 0.0, dtype=x_ptr.dtype.element_ty)
        for k0 in range(0, in_dim, BLOCK_K):
            k = k0 + tl.arange(0, BLOCK_K)
            x = tl.load(x_ptr + offs_m[:, None] * in_dim + k[None, :])
            p = tl.exp(x - xmax[:, None]) / ssum[:, None]
            p = tl.maximum(p, 0.0)                                  # clamp(min=0.0)
            w = tl.load(w_ptr + offs_n[:, None] * in_dim + k[None, :])  # [BLOCK_N, BLOCK_K]
            acc += tl.dot(p, tl.trans(w))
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

        BLOCK_K = 128
        BLOCK_N = 32
        grid = (1,)
        _fused[grid](x, w, b, out, M, in_dim, out_dim,
                     BLOCK_K=BLOCK_K, BLOCK_N=BLOCK_N)
        return out
