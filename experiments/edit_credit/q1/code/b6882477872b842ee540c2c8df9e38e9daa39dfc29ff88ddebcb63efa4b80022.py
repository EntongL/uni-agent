import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _layer1_kernel(
    Xp, W1p, B1p, Hp,
    M, K, N,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    # h1[m, n] = ReLU( sum_k x[m,k]*w1[n,k] + b1[n] )
    # X: [M, K], W1: [N, K] (Linear weight, out_features x in_features)
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)

    rm_mask = rm < M
    x_ptrs = Xp + rm[:, None] * K + rk[None, :]
    w_ptrs = W1p + rn[:, None] * K + rk[None, :]
    b_ptrs = B1p + rn

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, tl.cdiv(K, BK)):
        a = tl.load(x_ptrs, mask=rm_mask[:, None], other=0.0)
        b = tl.load(w_ptrs)
        acc += tl.dot(a, tl.trans(b))
        x_ptrs += BK
        w_ptrs += BK

    b_val = tl.load(b_ptrs)
    acc += b_val[None, :]
    acc = tl.maximum(acc, 0.0)

    h_ptrs = Hp + rm[:, None] * N + rn[None, :]
    tl.store(h_ptrs, acc.to(Hp.dtype.element_ty), mask=rm_mask[:, None])


@triton.jit
def _layer2_tril_kernel(
    Hp, W2p, B2p, OUTp,
    M, K, N,
    diagonal,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    # out[m, n] = tril(h1[m,k] @ w2[n,k]^T + b2[n], diagonal)
    # keep where (n - m) <= diagonal   i.e. n <= m + diagonal
    # W2: [N, K]
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)

    rm_mask = rm < M
    h_ptrs = Hp + rm[:, None] * K + rk[None, :]
    w_ptrs = W2p + rn[:, None] * K + rk[None, :]
    b_ptrs = B2p + rn

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, tl.cdiv(K, BK)):
        a = tl.load(h_ptrs, mask=rm_mask[:, None], other=0.0)
        b = tl.load(w_ptrs)
        acc += tl.dot(a, tl.trans(b))
        h_ptrs += BK
        w_ptrs += BK

    b_val = tl.load(b_ptrs)
    acc += b_val[None, :]

    # tril mask: element (m, n) kept if n - m <= diagonal  <=> n <= m + diagonal
    keep = (rn[None, :] - rm[:, None]) <= diagonal
    acc = tl.where(keep, acc, 0.0)

    out_ptrs = OUTp + rm[:, None] * N + rn[None, :]
    tl.store(out_ptrs, acc.to(OUTp.dtype.element_ty), mask=rm_mask[:, None])


class ModelNew(nn.Module):
    def __init__(self, num_features1, num_features2, num_features3, diagonal):
        super().__init__()
        self.sequential = nn.Sequential(
            nn.Linear(num_features1, num_features2), nn.ReLU(), nn.Linear(num_features2, num_features3)
        )
        self.diagonal = diagonal
        self.num_features1 = num_features1
        self.num_features2 = num_features2
        self.num_features3 = num_features3

    def forward(self, x):
        M = x.shape[0]
        K = self.num_features1      # in_features of layer1
        N1 = self.num_features2     # out_features of layer1 == in_features of layer2
        N2 = self.num_features3     # out_features of layer2
        diagonal = self.diagonal

        w1 = self.sequential[0].weight   # [N1, K]
        b1 = self.sequential[0].bias     # [N1]
        w2 = self.sequential[2].weight   # [N2, N1]
        b2 = self.sequential[2].bias     # [N2]

        dtype = x.dtype

        h1 = torch.empty((M, N1), device=x.device, dtype=dtype)
        out = torch.empty((M, N2), device=x.device, dtype=dtype)

        BM1, BN1, BK1 = 64, 64, 64
        BM2, BN2, BK2 = 64, 64, 64

        _layer1_kernel[(triton.cdiv(M, BM1), triton.cdiv(N1, BN1))](
            x, w1, b1, h1, M, K, N1,
            BM=BM1, BN=BN1, BK=BK1,
        )
        _layer2_tril_kernel[(triton.cdiv(M, BM2), triton.cdiv(N2, BN2))](
            h1, w2, b2, out, M, N1, N2, diagonal,
            BM=BM2, BN=BN2, BK=BK2,
        )
        return out


def get_inputs():
    return [torch.randn(batch_size, num_features1)]


def get_init_inputs():
    return [num_features1, num_features2, num_features3, diagonal]


batch_size = 128
num_features1 = 256
num_features2 = 128
num_features3 = 64
diagonal = -1
