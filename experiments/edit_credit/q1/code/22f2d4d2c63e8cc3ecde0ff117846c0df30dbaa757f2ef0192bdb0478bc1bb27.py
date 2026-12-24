import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_sequential_tril_kernel(
    # pointers
    Xp,          # [M, K1]   input activations
    W1p,         # [N1, K1]  layer1 weight (out_features x in_features)
    B1p,         # [N1]      layer1 bias
    W2p,         # [N2, N1]  layer2 weight
    B2p,         # [N2]      layer2 bias
    OUTp,        # [M, N2]   output (tril-masked)
    # dims (runtime where masked/tiled; N1/N2 baked constexpr for tl.arange)
    M, K1,
    diagonal,
    N1: tl.constexpr, N2: tl.constexpr,
    # block sizes
    BM: tl.constexpr, BK1: tl.constexpr,
):
    # One program per BM-row block computes the FULL [BM, N2] output block.
    #   Step 1: h1_full[BM, N1] = ReLU( X[rm,:] @ W1^T + b1 )      (layer1 + ReLU)
    #   Step 2: out[rm, n2]     = h1_full[BM,N1] @ W2^T[N1,N2] + b2 (layer2)
    #   Step 3: tril mask keep where (n2 - m) <= diagonal, store.
    pid_m = tl.program_id(0)

    rm = pid_m * BM + tl.arange(0, BM)
    rn1 = tl.arange(0, N1)                 # N1 constexpr (multiple of 16)
    rn2 = tl.arange(0, N2)                 # N2 constexpr (multiple of 16)
    rk1 = tl.arange(0, BK1)

    rm_mask = rm < M

    # ---- Step 1: h1_full[BM, N1] ----
    h1_acc = tl.zeros((BM, N1), dtype=tl.float32)
    x_base = Xp + rm[:, None] * K1 + rk1[None, :]      # [BM, BK1] at k1=0
    w1_base = W1p + rn1[:, None] * K1 + rk1[None, :]   # [N1, BK1] at k1=0
    for _ in range(0, tl.cdiv(K1, BK1)):
        a = tl.load(x_base, mask=rm_mask[:, None], other=0.0)            # [BM, BK1]
        w1t = tl.load(w1_base)                                          # [N1, BK1]
        h1_acc += tl.dot(a, tl.trans(w1t))                              # [BM, N1]
        x_base += BK1
        w1_base += BK1

    b1t = tl.load(B1p + rn1)                                            # [N1]
    h1_full = tl.maximum(h1_acc + b1t[None, :], 0.0)                    # ReLU -> [BM, N1]

    # ---- Step 2: out[BM, N2] = h1_full @ W2^T + b2 ----
    # W2 is [N2, N1]; W2^T[N1, N2] = trans(W2[rn2, rn1])
    w2 = tl.load(W2p + rn2[:, None] * N1 + rn1[None, :])                # [N2, N1]
    out_acc = tl.dot(h1_full, tl.trans(w2))                             # [BM, N2]
    b2t = tl.load(B2p + rn2)                                            # [N2]
    out_acc += b2t[None, :]

    # ---- Step 3: tril mask + store ----
    keep = (rn2[None, :] - rm[:, None]) <= diagonal
    out_acc = tl.where(keep, out_acc, 0.0)

    out_ptrs = OUTp + rm[:, None] * N2 + rn2[None, :]
    tl.store(out_ptrs, out_acc.to(OUTp.dtype.element_ty), mask=rm_mask[:, None])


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
        K1 = self.num_features1      # in_features of layer1
        N1 = self.num_features2      # out_features of layer1 == in_features of layer2
        N2 = self.num_features3      # out_features of layer2
        diagonal = self.diagonal

        w1 = self.sequential[0].weight   # [N1, K1]
        b1 = self.sequential[0].bias     # [N1]
        w2 = self.sequential[2].weight   # [N2, N1]
        b2 = self.sequential[2].bias     # [N2]

        dtype = x.dtype
        out = torch.empty((M, N2), device=x.device, dtype=dtype)

        # tl.dot M dim multiple of 16; keep h1_full [BM, N1] register block modest.
        BM = 16
        BK1 = 32

        grid = (triton.cdiv(M, BM),)
        _fused_sequential_tril_kernel[grid](
            x, w1, b1, w2, b2, out,
            M, K1, diagonal,
            N1=N1, N2=N2,
            BM=BM, BK1=BK1,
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
