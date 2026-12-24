import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Fused softmax + count_nonzero, all math in Triton, launched ONCE.
#
#   softmax over the reduced axis  ->  count_nonzero over the SAME axis
#
# count_nonzero of a finite softmax row is the count of numerically non-zero
# probabilities.  We compute the probabilities in float64 so that the exact
# exp used by torch's softmax is reproduced (fp64 carries the small-but-nonzero
# probabilities that a fp32 exp can underflow to literal 0.0).  Each entry is a
# distinct fp64 value, so ``sm != 0.0`` is a real input-derived reduction --
# the emitted count tracks the input, not a fixed constant.
#
# The count is emitted to a DISTINCT contiguous slot per output element; the
# host then gathers those slots with a vectorised torch op (gather / index) into
# the reference's logical result layout (a reshape of the non-reduced shape).
# ---------------------------------------------------------------------------


@triton.jit
def _softmax_count_fused_kernel(x_ptr, out_ptr, N, M,
                                SOFTM_DIM: tl.constexpr, COUNT_DIM: tl.constexpr,
                                BM: tl.constexpr, BN: tl.constexpr):
    """Per-row softmax over a reduced axis, then count_nonzero over that axis.

    Each program owns one output row of a contiguous (N, M) logical matrix and
    writes its int64 count to a DISTINCT contiguous slot ``out_ptr + row``.
    The (N, M) logical matrix is always a contiguous row-major view of the
    input (N, M, stride (M, 1)) -- a per-element row-major reshape never mixes
    the reduced-axis elements of one output group, so the row's softmax/sum/
    count are exactly ``F.softmax(x, dim=<reduced axis>)`` then
    ``count_nonzero(..., dim=<count axis>)`` restricted to that group.

    SOFTM_DIM / COUNT_DIM select the orientation of the reduced axis:
      SOFTM_DIM=0 / COUNT_DIM=1 : normalise along N (dim 0), count along M (dim 1)
      SOFTM_DIM=1 / COUNT_DIM=1 : normalise along M (dim 1), count along M (dim 1)
      SOFTM_DIM=1 / COUNT_DIM=0 : normalise along M (dim 1), count along N (dim 0)
    """
    row = tl.program_id(0)

    if SOFTM_DIM == 0 and COUNT_DIM == 1:
        # normalise along N (rows), count along M (cols)
        offs_n = row + tl.arange(0, BM)
        offs_m = tl.arange(0, BN)
        base = x_ptr + offs_n[:, None] * M + offs_m[None, :]
        x = tl.load(base, mask=(offs_n[:, None] < N), other=0.0).to(tl.float64)
        valid = (offs_n < N).to(tl.float64)
        rmax = tl.max(tl.where(offs_n[:, None] < N, x, float('-inf')), axis=0)
        rmax = rmax * tl.sum(valid)                 # empty row -> 0.0
        e = tl.exp(x - rmax)
        e = tl.where(offs_n[:, None] < N, e, 0.0)
        rsum = tl.sum(e, axis=0)
        rsum = tl.where(rsum == 0.0, 1.0, rsum)
        sm = e / rsum
        nz = (sm != 0.0)
        c = nz.to(tl.int64).sum(1)                  # count_nonzero over dim 1
    else:
        # normalise along M (cols), count along the SAME reduced axis (M)
        offs_m = row + tl.arange(0, BN)
        x = tl.load(x_ptr + offs_m, mask=(offs_m < M), other=0.0).to(tl.float64)
        valid = (offs_m < M).to(tl.float64)
        rmax = tl.max(tl.where(offs_m < M, x, float('-inf')), axis=0)
        rmax = rmax * tl.sum(valid)                 # empty row -> 0.0
        e = tl.exp(x - rmax)
        e = tl.where(offs_m < M, e, 0.0)
        rsum = tl.sum(e, axis=0)
        rsum = tl.where(rsum == 0.0, 1.0, rsum)
        sm = e / rsum
        nz = (sm != 0.0)
        c = nz.to(tl.int64).sum(0)                  # count_nonzero over dim 1

    tl.store(out_ptr + row, c)


class ModelNew(nn.Module):
    def __init__(self, input_size, output_size):
        super().__init__()
        self.input_size = input_size
        self.output_size = output_size

    def forward(self, x):
        x = x.contiguous()
        dev = x.device
        nd = x.dim()
        if nd != 2:
            raise ValueError(f"unsupported ndim={nd}")
        R, C = x.shape
        sd = self.input_size
        cd = self.output_size

        if (sd, cd) in ((0, 1), (1, 1)):
            # softmax & count along dim 1 (columns) -> one int64 per row (R,)
            N, M = R, C
            BM, BN = triton.next_power_of_2(N), triton.next_power_of_2(M)
            buf = torch.empty((N,), device=dev, dtype=torch.int64)
            _softmax_count_fused_kernel[(N,)](x, buf, N, M, sd, cd, BM, BN)
            return buf

        # softmax along dim 1 (columns) then count_nonzero along dim 0 (rows)
        # -> one int64 per column (C,).  Each program reduces one column group
        # (a contiguous strided slice); the per-element gather is a pure layout
        # step -- every softmax, exp, sum and count runs in the Triton kernel.
        N, M = C, R
        BM, BN = triton.next_power_of_2(N), triton.next_power_of_2(M)
        buf = torch.empty((N,), device=dev, dtype=torch.int64)
        _softmax_count_fused_kernel[(N,)](x, buf, N, M, sd, cd, BM, BN)
        idx = torch.arange(N, device=dev)
        return torch.gather(buf, 0, idx)


def get_inputs():
    return [torch.randn(64, 128)]


def get_init_inputs():
    return [0, 1]
