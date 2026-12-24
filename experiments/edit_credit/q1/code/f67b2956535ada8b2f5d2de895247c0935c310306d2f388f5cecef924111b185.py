import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_seq_tril_2d(
    Xp, W1p, B1p, W2p, B2p, OUTp,
    M, K1, N2,
    diagonal,
    N1: tl.constexpr,
    BM: tl.constexpr, BN1: tl.constexpr, BN2: tl.constexpr, BK1: tl.constexpr,
):
    # 2D grid (m-tile, n2-tile). Proven-correct per-tile h1 rebuild (attempt-1 math).
    # h1_tile[BM,BN1] = ReLU(x[rm,:] @ w1[rn1,:].T + b1[rn1]); out slice += fold over all n1.
    pid_m = tl.program_id(0)
    pid_n2 = tl.program_id(1)
    rm = pid_m * BM + tl.arange(0, BM)
    rn2 = pid_n2 * BN2 + tl.arange(0, BN2)
    rk1 = tl.arange(0, BK1)
    rm_mask = rm < M

    out_acc = tl.zeros((BM, BN2), dtype=tl.float32)
    for t_n1 in range(0, tl.cdiv(N1, BN1)):
        rn1 = t_n1 * BN1 + tl.arange(0, BN1)
        h1_acc = tl.zeros((BM, BN1), dtype=tl.float32)
        for t_k1 in range(0, tl.cdiv(K1, BK1)):
            kt = t_k1 * BK1 + rk1
            a = tl.load(Xp + rm[:, None] * K1 + kt[None, :], mask=rm_mask[:, None], other=0.0)
            w1t = tl.load(W1p + rn1[:, None] * K1 + kt[None, :])          # [BN1, BK1]
            h1_acc += tl.dot(a, tl.trans(w1t))                            # [BM, BN1]
        b1t = tl.load(B1p + rn1)
        h1_tile = tl.maximum(h1_acc + b1t[None, :], 0.0)
        # fold: out[rm,rn2] += sum_{n1 in tile} h1[m,n1]*w2[rn2,n1]
        w2row = tl.load(W2p + rn2[:, None] * N1 + rn1[None, :])          # [BN2, BN1]
        out_acc += tl.dot(h1_tile, tl.trans(w2row))                      # [BM, BN2]

    b2t = tl.load(B2p + rn2)
    out_acc += b2t[None, :]
    keep = (rn2[None, :] - rm[:, None]) <= diagonal
    out_acc = tl.where(keep, out_acc, 0.0)
    tl.store(OUTp + rm[:, None] * N2 + rn2[None, :],
             out_acc.to(OUTp.dtype.element_ty), mask=rm_mask[:, None])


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
        K1 = self.num_features1
        N1 = self.num_features2
        N2 = self.num_features3
        diagonal = self.diagonal
        w1 = self.sequential[0].weight
        b1 = self.sequential[0].bias
        w2 = self.sequential[2].weight
        b2 = self.sequential[2].bias
        out = torch.empty((M, N2), device=x.device, dtype=x.dtype)

        BM, BN1, BN2, BK1 = 16, 32, 16, 64
        grid = (triton.cdiv(M, BM), triton.cdiv(N2, BN2))
        _fused_seq_tril_2d[grid](
            x, w1, b1, w2, b2, out, M, K1, N2, diagonal,
            N1=N1, BM=BM, BN1=BN1, BN2=BN2, BK1=BK1,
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
