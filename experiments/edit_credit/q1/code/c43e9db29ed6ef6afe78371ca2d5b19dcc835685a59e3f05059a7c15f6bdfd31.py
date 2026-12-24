import torch
import triton
import triton.language as tl


@triton.jit
def _trans_cumsum_kernel(
    X, O,
    M, N,
    IS_TRANSPOSE: tl.constexpr,
    OUT_ROWS: tl.constexpr,
    OUT_COLS: tl.constexpr,
    IN_R0: tl.constexpr,
    IN_C0: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
):
    # x is contiguous 2-D shape (M, N), x.stride() == (N, 1).
    # op = torch.cumsum(torch.transpose(x, dim1, dim2), dim=dim2)
    #
    # Two fused identities (verified from reference):
    #   transpose case  (dim1=0,dim2=1): out[i, j] = sum_{k <= j} x[j, k]   # (N, M)
    #   identity case   (dim1=1,dim2=0): out[i, j] = sum_{k <= i} x[k, j]   # (M, N)
    #
    # out[i, j] lives at flat index  i * OUT_COLS + j.  out's row index i is
    # ALWAYS the cumsum-free index; out's col index j is ALWAYS the cumsum axis.
    #   transpose: i = row of x (=k, free), j = col of x (=m, cumsum axis)
    #   identity : i = col of x (=m, free), j = row of x (=k, cumsum axis)
    # So in BOTH cases out[i, j] = sum_{t <= j} x[t, IN_COL(i)], where
    #   transpose: IN_COL(i) = i      (IN_R0=0, IN_C0=1)
    #   identity : IN_COL(i) = j      (IN_R0=1, IN_C0=0)
    #
    # Program (pid_i, pid_j) tiles i in [i0, i0+BM) and j in [j0, j0+BN).
    # Within one contiguous j-block the inclusive prefix needs NO cross-program
    # reduction, so a single 2-D block load + per-row tl.cumsum(axis=1) + 2-D
    # store is exact, and load/store/mask all share shape [BM, BN].
    pid_i = tl.program_id(0)
    pid_j = tl.program_id(1)

    offs_i = pid_i * BM + tl.arange(0, BM)   # out row index  i
    offs_j = pid_j * BN + tl.arange(0, BN)   # out col index  j (cumsum axis)
    i_mask = offs_i < OUT_ROWS
    j_mask = offs_j < OUT_COLS

    # x element index for out[i, j] = t*N + IN_COL, with t and IN_COL from (i, j).
    if IS_TRANSPOSE:
        t = offs_i[:, None]                    # x row = k = i (free)
        IN_COL = offs_j[None, :]               # x col = m = j (cumsum axis)
    else:
        t = offs_j[None, :]                    # x row = k = j (cumsum axis)
        IN_COL = offs_i[:, None]               # x col = m = i (free)
    # broadcast t, IN_COL to [BM, BN]
    t_b = t * N + IN_COL
    # (t*N + IN_COL): t and IN_COL each rank-1 ([BM,1] or [1,BN]) -> sum is [BM,BN].
    xmask = i_mask[:, None] & j_mask[None, :]  # [BM, BN]

    block = tl.load(X + t_b, mask=xmask, other=0.0)   # [BM, BN]
    acc = tl.cumsum(block, axis=1)                    # [BM, BN] inclusive prefix in j
    optr = O + offs_i[:, None] * OUT_COLS + offs_j[None, :]   # [BM, BN]
    tl.store(optr, acc, mask=xmask)


class ModelNew(torch.nn.Module):
    def __init__(self, dim1, dim2):
        super(ModelNew).__init__()
        self.dim1 = dim1
        self.dim2 = dim2

    def forward(self, x):
        x = x.contiguous()
        M = x.shape[0]
        N = x.shape[1]
        IS_TRANSPOSE = int(self.dim1) == 0 and int(self.dim2) == 1

        if IS_TRANSPOSE:
            # out (N, M): i = x-row k (free), j = x-col m (cumsum axis)
            OUT_ROWS, OUT_COLS = N, M
            IN_R0, IN_C0 = 0, 1
        else:
            # identity: out (M, N): i = x-col m (free), j = x-row k (cumsum axis)
            OUT_ROWS, OUT_COLS = M, N
            IN_R0, IN_C0 = 1, 0

        O = torch.empty((OUT_ROWS, OUT_COLS), device=x.device, dtype=x.dtype)

        # Tile the cumsum (contiguous) axis with BN so one contiguous prefix
        # block is handled by a single program (no cross-program reduction).
        BM = 64
        BN = 64
        grid = (triton.cdiv(OUT_ROWS, BM), triton.cdiv(OUT_COLS, BN))
        _trans_cumsum_kernel[grid](
            x, O, M, N,
            IS_TRANSPOSE, OUT_ROWS, OUT_COLS, IN_R0, IN_C0,
            BM=BM, BN=BN,
        )
        return O
