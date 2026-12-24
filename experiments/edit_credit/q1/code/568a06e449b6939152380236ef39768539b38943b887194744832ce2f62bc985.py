import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Kernel 1: fused Linear + tanh
#   Y[M, N] = tanh(X[M, K] @ W[N, K]^T + B[N])
# ---------------------------------------------------------------------------
@triton.jit
def _linear_tanh_kernel(X, W, B, Y,
                        M, N, K,
                        BLOCK_M: tl.constexpr,
                        BLOCK_N: tl.constexpr,
                        BLOCK_K: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    x_ptrs = X + offs_m[:, None] * K + offs_k[None, :]
    w_ptrs = W + offs_n[:, None] * K + offs_k[None, :]

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _ in range(0, K, BLOCK_K):
        x = tl.load(x_ptrs)
        w = tl.load(w_ptrs)
        acc += tl.dot(x, tl.trans(w))
        x_ptrs += BLOCK_K
        w_ptrs += BLOCK_K

    b = tl.load(B + offs_n).to(tl.float32)
    acc += b[None, :]
    acc = tl.math.tanh(acc)

    y_ptrs = Y + offs_m[:, None] * N + offs_n[None, :]
    tl.store(y_ptrs, acc.to(Y.dtype.element_ty))


# ---------------------------------------------------------------------------
# Global ascending sort via selection (rank by comparisons), no cumsum.
#
# rank(i) = #{ j : (v[j] < v[i]) or (v[j] == v[i] and j < i) }
# is a permutation of 0..N-1 (ties broken by index, matching torch.sort's
# stable order).  We accumulate each contribution with tl.atomic_add and
# scatter element i into slot rank(i).
# ---------------------------------------------------------------------------
@triton.jit
def _rank_kernel(X, RANK, N,
                 BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N

    v = tl.load(X + offs, mask=mask, other=float('-inf'))
    v2 = tl.where(mask, v, float('inf'))

    r = tl.zeros((BLOCK,), dtype=tl.int32)
    for _ in range(0, N, BLOCK):
        j = _ + tl.arange(0, BLOCK)
        jm = j < N
        w = tl.load(X + j, mask=jm, other=float('-inf'))
        w2 = tl.where(jm, w, float('inf'))
        less = (w2[None, :] < v[:, None])
        tie = (w2[None, :] == v[:, None]) & (j[None, :] < offs[:, None])
        contrib = tl.sum((less | tie).to(tl.int32), axis=1)
        r += contrib
    tl.store(RANK + offs, r, mask=mask)


@triton.jit
def _scatter_kernel(X, RANK, OUT, N,
                    BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    v = tl.load(X + offs, mask=mask, other=0.0)
    pos = tl.load(RANK + offs, mask=mask, other=0)
    tl.store(OUT + pos, v, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        w = self.linear.weight
        b = self.linear.bias
        K = self.in_features
        N = self.out_features
        M = x.shape[0]
        dtype = x.dtype
        dev = x.device

        # 1) Linear + tanh
        Y = torch.empty((M, N), dtype=dtype, device=dev)
        BLOCK_M = 32
        BLOCK_N = 32
        BLOCK_K = 32
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _linear_tanh_kernel[grid](x, w, b, Y, M, N, K,
                                  BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K)

        total = M * N
        if total <= 1:
            return Y

        # 2) global ascending sort of flattened Y (selection / rank)
        yflat = Y.reshape(-1)
        RANK = torch.zeros((total,), dtype=torch.int32, device=dev)
        SB = 128
        _rank_kernel[(triton.cdiv(total, SB),)](yflat, RANK, total, BLOCK=SB)

        OUT = torch.empty((total,), dtype=dtype, device=dev)
        _scatter_kernel[(triton.cdiv(total, SB),)](yflat, RANK, OUT, total, BLOCK=SB)
        return OUT.reshape(M, N)


batch_size = 32
in_features = 1024
out_features = 512


def get_inputs():
    return [torch.randn(batch_size, in_features)]


def get_init_inputs():
    return [in_features, out_features]
