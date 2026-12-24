import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_seq_tril_m_only(
    Xp, W1p, B1p, W2p, B2p, OUTp,
    M, K1,
    diagonal,
    N1: tl.constexpr, N2: tl.constexpr,
    BM: tl.constexpr, BN1: tl.constexpr, BN2: tl.constexpr, BK1: tl.constexpr,
):
    # grid over M only. Each program: BM rows -> full [BM, N2] output.
    # Rebuild h1 per n1-tile (small proven dots), fold each h1_tile into every n2-tile.
    pid_m = tl.program_id(0)
    rm = pid_m * BM + tl.arange(0, BM)
    rk1 = tl.arange(0, BK1)
    rn1c = tl.arange(0, BN1)
    rn2c = tl.arange(0, BN2)
    rm_mask = rm < M

    # persistent out accumulator for ALL n2 handled by this program = full N2
    # we tile n2 inside; keep a [BM, BN2] acc per n2-tile by looping n2 outermost-free.
    # Instead accumulate directly by writing partial sums: loop n1, and within it loop n2,
    # adding dot into a running [BM, N2]? Simpler: hold out_acc as [BM, BN2] and store after
    # summing over n1 requires n1 outer. We do: for n2_tile: for n1_tile: acc[BM,BN2]+=dot.
    # That rebuilds h1 per (n2_tile,n1_tile) -> redundancy again. To avoid, do n1 outer:
    #   need to add same h1_tile contribution to every n2_tile's slice -> but slices are
    #   different memory of one [BM,N2]; keep full [BM,N2] acc is big. Use small: keep acc
    #   as [BM,BN2] is only one n2 tile. So we MUST keep full [BM,N2] OR recompute h1.
    #
    # Given N2=64 small, keep full out_acc [BM, N2] and load full w2 row-block per n1-tile:
    #   fold_full: out_acc[BM,N2] += dot(h1_tile[BM,BN1], w2row_T[BN1, N2])
    # dot N-dim = N2=64. Accept (<=64). h1 dot N-dim=BN1=32. All M/K small.

    out_acc = tl.zeros((BM, N2), dtype=tl.float32)

    for t_n1 in range(0, tl.cdiv(N1, BN1)):
        rn1 = t_n1 * BN1 + rn1c
        # build h1_tile[BM, BN1] = ReLU(x[rm,:] @ w1[rn1,:].T + b1[rn1])
        h1_acc = tl.zeros((BM, BN1), dtype=tl.float32)
        for t_k1 in range(0, tl.cdiv(K1, BK1)):
            kt = t_k1 * BK1 + rk1
            a = tl.load(Xp + rm[:, None] * K1 + kt[None, :], mask=rm_mask[:, None], other=0.0)
            w1t = tl.load(W1p + rn1[:, None] * K1 + kt[None, :])          # [BN1, BK1]
            h1_acc += tl.dot(a, tl.trans(w1t))                            # [BM, BN1]
        b1t = tl.load(B1p + rn1)
        h1_tile = tl.maximum(h1_acc + b1t[None, :], 0.0)

        # fold into all n2: out_acc[BM,N2] += sum_{n1 in tile} h1_tile[m,n1]*w2[n2,n1]
        # w2[n2_all, rn1] is [N2, BN1]; trans -> [BN1, N2]; dot [BM,BN1]x[BN1,N2]
        rn2_all = tl.arange(0, N2)
        w2row = tl.load(W2p + rn2_all[:, None] * N1 + rn1[None, :])       # [N2, BN1]
        out_acc += tl.dot(h1_tile, tl.trans(w2row))                       # [BM, N2]

    b2t = tl.load(B2p + tl.arange(0, N2))
    out_acc += b2t[None, :]

    rn2m = tl.arange(0, N2)
    keep = (rn2m[None, :] - rm[:, None]) <= diagonal
    out_acc = tl.where(keep, out_acc, 0.0)
    tl.store(OUTp + rm[:, None] * N2 + rn2m[None, :],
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

        BM, BN1, BN2, BK1 = 16, 32, 32, 32
        grid = (triton.cdiv(M, BM),)
        _fused_seq_tril_m_only[grid](
            x, w1, b1, w2, b2, out, M, K1, diagonal,
            N1=N1, N2=N2, BM=BM, BN1=BN1, BN2=BN2, BK1=BK1,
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
