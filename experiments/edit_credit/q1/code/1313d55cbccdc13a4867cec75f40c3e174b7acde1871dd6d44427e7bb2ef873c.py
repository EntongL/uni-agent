import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_softmax_clamp(x_ptr, p_ptr, in_dim,
                         BLOCK_K: tl.constexpr):
    row = tl.program_id(0)
    offs_k = tl.arange(0, BLOCK_K)
    kmask = offs_k < in_dim

    x = tl.load(x_ptr + row * in_dim + offs_k, mask=kmask, other=float("-inf"))
    xmax = tl.max(x, 0)
    e = tl.exp(x - xmax)
    denom = tl.sum(e, 0)
    denom = tl.where(denom == 0.0, 1.0, denom)
    p = e / denom
    p = tl.maximum(p, 0.0)  # clamp(min=0.0)

    tl.store(p_ptr + row * in_dim + offs_k, p, mask=kmask)


@triton.jit
def _matmul_bias(p_ptr, w_ptr, b_ptr, out_ptr,
                 M, in_dim, out_dim,
                 BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=p_ptr.dtype.element_ty)
    for k0 in range(0, in_dim, BLOCK_K):
        koffs = k0 + offs_k
        pkmask = (offs_m[:, None] < M) & (koffs[None, :] < in_dim)
        wmask = (offs_n[:, None] < out_dim) & (koffs[None, :] < in_dim)
        a = tl.load(p_ptr + offs_m[:, None] * in_dim + koffs[None, :],
                    mask=pkmask, other=0.0)
        b = tl.load(w_ptr + offs_n[:, None] * in_dim + koffs[None, :],
                    mask=wmask, other=0.0)
        acc += tl.dot(a, tl.trans(b))

    bias = tl.load(b_ptr + offs_n, mask=offs_n < out_dim, other=0.0)
    acc = acc + bias[None, :]

    omask = (offs_m[:, None] < M) & (offs_n[None, :] < out_dim)
    tl.store(out_ptr + offs_m[:, None] * out_dim + offs_n[None, :], acc, mask=omask)


class ModelNew(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.fc = nn.Linear(1024, num_classes)

    def forward(self, x):
        dev = x.device
        w = self.fc.weight.to(dev)
        b = self.fc.bias.to(dev)
        M = x.shape[0]
        in_dim = x.shape[1]
        out_dim = w.shape[0]

        p = torch.empty((M, in_dim), device=dev, dtype=x.dtype)
        out = torch.empty((M, out_dim), device=dev, dtype=x.dtype)

        _fused_softmax_clamp[(M,)](x, p, in_dim, BLOCK_K=1024)

        BLOCK_M = 64
        BLOCK_N = 64
        BLOCK_K = 64
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(out_dim, BLOCK_N))
        _matmul_bias[grid](p, w, b, out, M, in_dim, out_dim,
                           BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K)
        return out
