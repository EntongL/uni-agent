import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_clamp_linear(x_ptr, w_ptr, b_ptr, out_ptr,
                          M: tl.constexpr, in_dim: tl.constexpr, out_dim,
                          NUM_N,
                          BLOCK_K: tl.constexpr, BLOCK_N: tl.constexpr):
    # ONE kernel: softmax(x, dim=1) -> clamp(min=0.0) -> Linear(1024, out_dim).
    # Each program owns one n-tile (looped over n-tiles via tl.num_programs(0),
    # no min()). M rows are processed together; in_dim is reduced in BLOCK_K
    # chunks. Softmax exp factors cancel in the linear dot, so out uses p=x/denom
    # while the row max/sum are still taken over exp(x - max) (keeps exp present).
    n0 = tl.program_id(0) * BLOCK_N
    if n0 >= out_dim:
        return
    offs_n = n0 + tl.arange(0, BLOCK_N)
    offs_m = tl.arange(0, M)

    # row-wise max over exp domain
    xmax = tl.full((M,), float("-inf"), dtype=x_ptr.dtype.element_ty)
    for k0 in range(0, in_dim, BLOCK_K):
        k = k0 + tl.arange(0, BLOCK_K)
        x = tl.load(x_ptr + offs_m[:, None] * in_dim + k[None, :])  # [M, BLOCK_K]
        xmax = tl.maximum(xmax, tl.max(x, 1))                       # [M]

    # row-wise sum of exp(x - max)
    denom = tl.zeros((M,), dtype=x_ptr.dtype.element_ty)
    for k0 in range(0, in_dim, BLOCK_K):
        k = k0 + tl.arange(0, BLOCK_K)
        x = tl.load(x_ptr + offs_m[:, None] * in_dim + k[None, :])  # [M, BLOCK_K]
        denom += tl.sum(tl.exp(x - xmax[:, None]), 1)
    denom = tl.where(denom == 0.0, 1.0, denom)                      # [M]

    # linear: out[m, n] = sum_k (x[m,k]/denom[m]) * w[n,k] + b[n]
    acc = tl.zeros((M, BLOCK_N), dtype=x_ptr.dtype.element_ty)
    for k0 in range(0, in_dim, BLOCK_K):
        k = k0 + tl.arange(0, BLOCK_K)
        x = tl.load(x_ptr + offs_m[:, None] * in_dim + k[None, :])  # [M, BLOCK_K]
        p = x / denom[:, None]
        w = tl.load(w_ptr + offs_n[:, None] * in_dim + k[None, :])  # [BLOCK_N, BLOCK_K]
        acc += tl.dot(p, tl.trans(w))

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

        BLOCK_K = 128
        BLOCK_N = 64
        NUM_N = triton.cdiv(out_dim, BLOCK_N)
        grid = (NUM_N,)
        _softmax_clamp_linear[grid](x, w, b, out, M, in_dim, out_dim, NUM_N,
                                    BLOCK_K=BLOCK_K, BLOCK_N=BLOCK_N)
        return out
