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
    # dims
    M, K1, N1, N2,
    diagonal,
    # block sizes
    BM: tl.constexpr, BN2: tl.constexpr, BN1: tl.constexpr, BK1: tl.constexpr,
    GROUP_N1_LOOPS: tl.constexpr,   # number of N1 tiles (loop count), runtime-safe via cdiv
):
    # out[m, n2] = sum_{n1} ReLU( sum_{k1} x[m,k1]*w1[n1,k1] + b1[n1] ) * w2[n2,n1] + b2[n2]
    # then tril: keep where (n2 - m) <= diagonal
    #
    # Single program computes a [BM, BN2] tile of the FINAL output.
    # We loop over N1 in BN1 tiles; for each tile we rebuild the h1 tile
    # [BM, BN1] from X (looping K1) and immediately fold it into out_acc.
    pid_m = tl.program_id(0)
    pid_n2 = tl.program_id(1)

    rm = pid_m * BM + tl.arange(0, BM)
    rn2 = pid_n2 * BN2 + tl.arange(0, BN2)
    rk1 = tl.arange(0, BK1)

    rm_mask = rm < M

    out_acc = tl.zeros((BM, BN2), dtype=tl.float32)

    # base pointers
    x_base = Xp + rm[:, None] * K1          # [BM, K1] row start
    # b2 addend (constant over n1 loop) added once at the end

    num_n1_tiles = tl.cdiv(N1, BN1)
    for t_n1 in range(0, num_n1_tiles):
        rn1 = t_n1 * BN1 + tl.arange(0, BN1)

        # ---- build h1 tile [BM, BN1] = ReLU( x[rm,:] @ w1[rn1,:].T + b1[rn1] ) ----
        h1_acc = tl.zeros((BM, BN1), dtype=tl.float32)
        # loop over K1 in BK1 tiles
        for t_k1 in range(0, tl.cdiv(K1, BK1)):
            k1_off = t_k1 * BK1
            kt = k1_off + rk1
            kmask = kt < K1
            a_ptrs = x_base + kt[None, :]                       # [BM, BK1]
            a = tl.load(a_ptrs, mask=rm_mask[:, None] & kmask[None, :], other=0.0)
            w1_ptrs = W1p + rn1[:, None] * K1 + kt[None, :]     # [BN1, BK1]
            w1t = tl.load(w1_ptrs, mask=kmask[None, :], other=0.0)
            h1_acc += tl.dot(a, tl.trans(w1t))

        b1t = tl.load(B1p + rn1)                                 # [BN1]
        h1_acc += b1t[None, :]
        h1_tile = tl.maximum(h1_acc, 0.0)                        # ReLU

        # ---- fold into out: out_acc[rm, rn2] += sum_{n1} h1[rm,n1]*w2[rn2,n1] ----
        # w2[rn2, rn1] is [BN2, BN1]; we need h1[BM,BN1] @ w2^T[BN1,BN2]
        w2_ptrs = W2p + rn2[:, None] * N1 + rn1[None, :]         # [BN2, BN1]
        w2t = tl.load(w2_ptrs)                                   # [BN2, BN1]
        out_acc += tl.dot(h1_tile, tl.trans(w2t))                # [BM, BN2]

    b2t = tl.load(B2p + rn2)                                     # [BN2]
    out_acc += b2t[None, :]

    # tril mask on FINAL (m, n2): keep where (n2 - m) <= diagonal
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

        # Block sizes: keep every dot dim a multiple of 16 and >=16.
        BM = 32
        BN2 = 32
        BN1 = 32
        BK1 = 32

        grid = (triton.cdiv(M, BM), triton.cdiv(N2, BN2))
        _fused_sequential_tril_kernel[grid](
            x, w1, b1, w2, b2, out,
            M, K1, N1, N2, diagonal,
            BM=BM, BN2=BN2, BN1=BN1, BK1=BK1, GROUP_N1_LOOPS=0,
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
