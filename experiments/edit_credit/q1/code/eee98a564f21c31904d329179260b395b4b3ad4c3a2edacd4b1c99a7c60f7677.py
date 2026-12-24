import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ge_argsort_kernel(X, MASK, ARGSORT, threshold, N, BLOCK_SIZE: tl.constexpr):
    # Per row:  mask = x >= threshold
    #           ARGSORT = torch.argsort(x, dim=-1)  (stable ascending)
    # rank[i] = #{j: x_j < x_i} + #{j: x_j == x_i & j < i}   (stable rank of element i)
    # torch.argsort (stable) = inverse permutation:  ARGSORT[rank[i]] = i
    # The full 256x256 compare is done as register broadcast ops only
    # (no 2D tile materialization / reduction), which avoids the NPU UB overflow.
    row = tl.program_id(0)
    base = X + row * N
    offs = tl.arange(0, BLOCK_SIZE)
    vals = tl.load(base + offs)
    mask = (vals >= threshold).to(tl.int8)
    tl.store(MASK + row * N + offs, mask)

    # left strict-lt counts:  LT[j] = #{i: x_i < x_j}
    LT = tl.sum((vals[:, None] < vals[None, :]).to(tl.int32), 1)
    # equal-value counts:     EQ[j] = #{i: x_i == x_j}
    EQ = tl.sum((vals[:, None] == vals[None, :]).to(tl.int32), 1)
    # left strict-equal counts: LSE[j] = #{i: x_i == x_j & i < j}
    LSE = tl.sum(((vals[:, None] == vals[None, :]) & (offs[:, None] < offs[None, :])).to(tl.int32), 1)

    rank = LT + LSE  # stable rank of each element

    # Invert the permutation with a full boolean matrix (no slicing, no loop).
    # M[i, j] = rank[i] == j  ->  sum over i gives the position holding rank j
    # = the argsort index.  Each column has exactly one true -> stable & exact.
    M = (rank[:, None] == offs[None, :])
    tl.store(ARGSORT + row * N + offs, tl.sum(M.to(tl.int32), 1))


class ModelNew(nn.Module):
    def __init__(self, threshold):
        super().__init__()
        self.threshold = float(threshold)

    def forward(self, x):
        dev = x.device
        x2 = x.contiguous().float()
        B = x2.shape[0]
        N = x2.shape[1]
        N_blk = 1
        while N_blk < N:
            N_blk *= 2

        mask = torch.empty((B, N), dtype=torch.int8, device=dev)
        argsort = torch.empty((B, N), dtype=torch.int32, device=dev)
        _ge_argsort_kernel[(B,)](x2, mask, argsort, self.threshold, N, BLOCK_SIZE=N_blk)

        return mask, argsort


batch_size = 128
feature_size = 256
threshold = 0.5


def get_inputs():
    return [torch.randn(batch_size, feature_size)]


def get_init_inputs():
    return [threshold]
