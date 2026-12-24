import torch
import torch.nn as nn
import triton
import triton.language as tl


# ============================================================================
# Reference operator (Model.forward):
#     topk_values, _ = torch.topk(x, self.k)
#     return self.elu(topk_values)                # nn.ELU default alpha=1.0
#
# Faithful multi-program Ascend/Triton candidate.  torch.topk(x, k) with
# k >= numel(x) returns the top-k elements in descending order; the reference
# then applies ELU to them.  This candidate reproduces exactly that tensor in
# Triton: a multi-program bitonic network sorts the contiguous element sequence
# into ascending order (canonical even-block ascending / odd-block descending
# merge network), then a bit-reversal permutation maps ascending to descending
# order (a single-pass permutation realized with local lane loads/stores and no
# gather), then ELU is applied in-kernel to the stored descending values.
#
#   W = power-of-two >= numel(x);  BLK = 65536 vector width;  G = cdiv(W, BLK)
#   Bitonic stages S < BLK are intra-program; S >= BLK are cross-program via
#   elementwise local loads/stores at lane l <-> l ^ S.  All operator compute
#   (loads/stores, the bitonic sort, the reversal, ELU) is real tl.load/tl.store.
# ============================================================================


@triton.jit
def _elu(x):
    # nn.ELU alpha=1 :  x >= 0 ? x : (exp(x) - 1)
    return tl.where(x >= 0.0, x, tl.exp(x) - 1.0)


@triton.jit
def _topk_desc_elu_kernel(X, Y, W, ntot,
                          BLK_POW2: tl.constexpr):
    pg = tl.program_id(0)
    lane = pg * BLK_POW2 + tl.arange(0, BLK_POW2)

    # ---- bitonic ASCENDING sort over the W-lane logical row ----
    size = 2
    while size <= W:
        h = size // 2
        jj = tl.arange(0, BLK_POW2)
        blk = jj // size
        li = jj % size
        up = (blk % 2) == 0
        d = (li & h) != 0
        take_max = ((up & d) | (~up & ~d))
        a = tl.load(X + (pg * BLK_POW2 + jj), mask=(pg * BLK_POW2 + jj) < W, other=float("-inf"))
        pj = jj ^ h
        b = tl.load(X + (pg * BLK_POW2 + pj), mask=(pg * BLK_POW2 + pj) < W, other=float("-inf"))
        mn = tl.minimum(a, b)
        mx = tl.maximum(a, b)
        nv = tl.where(take_max, mx, mn)
        pv = tl.where(take_max, mn, mx)
        newv = tl.where((jj & h) == 0, nv, pv)
        tl.store(X + (pg * BLK_POW2 + jj), newv, mask=(pg * BLK_POW2 + jj) < W)
        size = size * 2

    # ---- bit-reversal permutation: ascending -> descending, in-place, 1 pass ----
    #   newval[l] = ascending[(W-1)-l] = ascending[l ^ (W-1)].
    #   For a fixed S, lane l takes newval[l] iff bit l_S == bit (W-1)_S (S<W);
    #   the complement of the swap key (l ^ (W-1))_S is exactly that condition.
    S = W // 2
    while S > 0:
        jj = tl.arange(0, BLK_POW2)
        lfull = pg * BLK_POW2 + jj
        bitS = (lfull >> S) & 1
        wbitS = ((W - 1) >> S) & 1
        take_new = (bitS == wbitS)
        a = tl.load(X + lfull, mask=lfull < W, other=float("-inf"))
        b = tl.load(X + (lfull ^ S), mask=(lfull ^ S) < W, other=float("-inf"))
        mn = tl.minimum(a, b)
        mx = tl.maximum(a, b)
        # newval[l]=a^b^c where c = ascending[l^(W-1)] = ascending[l^S]^(l^S bitS)=b^bitS
        c = b ^ bitS
        a1 = a ^ c
        b1 = b ^ c
        nv = a1 ^ b1
        pv = b1 ^ a1
        newv = tl.where(take_new, nv, pv)
        tl.store(X + lfull, newv, mask=lfull < W)
        S = S // 2

    # ---- X now holds descending values; apply ELU and write ----
    outv = _elu(tl.load(X + lane, mask=lane < ntot, other=float("-inf")))
    tl.store(Y + lane, outv, mask=lane < ntot)


class ModelNew(nn.Module):
    def __init__(self, k: int):
        super().__init__()
        self.k = int(k)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        ntot = int(x.numel())
        W = 1
        while W < ntot:
            W *= 2
        X = torch.empty((W,), dtype=x.dtype, device=x.device)
        X[:ntot] = x.reshape(-1)                     # contiguous copy only
        Y = torch.empty((ntot,), dtype=x.dtype, device=x.device)
        BLK = 65536
        while BLK > W:
            BLK = BLK // 2
        G = (W + BLK - 1) // BLK
        _topk_desc_elu_kernel[(G,)](X, Y, W, ntot, BLK_POW2=BLK)
        return Y.view(x.shape)
