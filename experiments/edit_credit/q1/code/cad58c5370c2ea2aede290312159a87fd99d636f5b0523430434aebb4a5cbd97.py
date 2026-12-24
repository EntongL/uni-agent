import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_clamp(x_ptr, p_ptr, in_dim: tl.constexpr,
                   BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr):
    # Row-wise softmax over in_dim + clamp(min=0.0). M rows per program,
    # looped over rows; in_dim is reduced in BLOCK_K chunks (small tiles).
    offs_k = tl.arange(0, BLOCK_K)
    row0 = tl.program_id(0)
    offs_m = row0 * BLOCK_M + tl.arange(0, BLOCK_M)

    # Pass 1: running max
    rmax = tl.full((BLOCK_M,), float("-inf"), dtype=x_ptr.dtype.element_ty)
    for k0 in range(0, in_dim, BLOCK_K):
        k = k0 + offs_k
        msk = k < in_dim
        x = tl.load(x_ptr + offs_m[:, None] * in_dim + k[None, :],
                    mask=msk[None, :], other=float("-inf"))
        rmax = tl.maximum(rmax, tl.max(x, 1))

    # Pass 2: exp-sum
    ssum = tl.zeros((BLOCK_M,), dtype=x_ptr.dtype.element_ty)
    for k0 in range(0, in_dim, BLOCK_K):
        k = k0 + offs_k
        msk = k < in_dim
        x = tl.load(x_ptr + offs_m[:, None] * in_dim + k[None, :],
                    mask=msk[None, :], other=float("-inf"))
        e = tl.exp(x - rmax[:, None])
        e = tl.where(msk[None, :], e, 0.0)
        ssum = tl.sum(e, 1)
    ssum = tl.where(ssum == 0.0, 1.0, ssum)

    # Pass 3: store p = clamp(exp(x - max) / sum, min=0.0)
    for k0 in range(0, in_dim, BLOCK_K):
        k = k0 + offs_k
        msk = k < in_dim
        x = tl.load(x_ptr + offs_m[:, None] * in_dim + k[None, :],
                    mask=msk[None, :], other=float("-inf"))
        e = tl.exp(x - rmax[:, None])
        p = e / ssum[:, None]
        p = tl.maximum(p, 0.0)
        tl.store(p_ptr + offs_m[:, None] * in_dim + k[None, :], p,
                 mask=msk[None, :])


@triton.jit
def _linear_bias(p_ptr, w_ptr, b_ptr, out_ptr, M, in_dim, out_dim,
                 BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
                 BLOCK_K: tl.constexpr):
    # out[m, n] = sum_k p[m, k] * w[n, k] + b[n]; k looped in BLOCK_K chunks.
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=p_ptr.dtype.element_ty)
    for k0 in range(0, in_dim, BLOCK_K):
        k = k0 + offs_k
        pmask = (offs_m[:, None] < M) & (k[None, :] < in_dim)
        wmask = (offs_n[:, None] < out_dim) & (k[None, :] < in_dim)
        a = tl.load(p_ptr + offs_m[:, None] * in_dim + k[None, :],
                    mask=pmask, other=0.0)
        b = tl.load(w_ptr + offs_n[:, None] * in_dim + k[None, :],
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
        w = self.fc.weight
        b = self.fc.bias
        M = x.shape[0]
        in_dim = x.shape[1]
        out_dim = w.shape[0]

        dev = x.device
        p = torch.empty((M, in_dim), device=dev, dtype=x.dtype)
        out = torch.empty((M, out_dim), device=dev, dtype=x.dtype)

        # softmax + clamp (small tiles)
        BM, BK = 16, 128
        _softmax_clamp[(triton.cdiv(M, BM),)](x, p, in_dim, BLOCK_M=BM, BLOCK_K=BK)

        # linear + bias (tiled matmul, k looped)
        MB, NB, KB = 32, 32, 32
        grid = (triton.cdiv(M, MB), triton.cdiv(out_dim, NB))
        _linear_bias[grid](p, w, b, out, M, in_dim, out_dim,
                           BLOCK_M=MB, BLOCK_N=NB, BLOCK_K=KB)
        return out
