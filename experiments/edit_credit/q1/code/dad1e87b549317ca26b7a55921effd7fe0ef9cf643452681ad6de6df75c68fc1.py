import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_row_tile(Xp, Op, nM, nN,
                      BM: tl.constexpr, BN: tl.constexpr):
    pid0 = tl.program_id(0)
    rows = pid0 * BM + tl.arange(0, BM)
    cols = tl.arange(0, BN)
    row_valid = rows < nM
    col_valid = cols < nN
    valid2d = row_valid[:, None] & col_valid[None, :]
    ptrs = Xp + rows[:, None] * nN + cols[None, :]
    vals = tl.load(ptrs, mask=valid2d, other=0.0)
    vals_masked = tl.where(valid2d, vals, -1e6)
    rmax = tl.max(vals_masked, axis=1)
    diff = vals_masked - rmax[:, None]
    exps = tl.exp(diff)
    exps_zeroed = tl.where(col_valid[None, :], exps, 0.0)
    rsum = tl.sum(exps_zeroed, axis=1)
    rsum_safe = tl.where(rsum > 0.0, rsum, 1.0)
    result = exps / rsum_safe[:, None]
    result_clean = tl.where(valid2d, result, 0.0)
    out_ptrs = Op + rows[:, None] * nN + cols[None, :]
    tl.store(out_ptrs, result_clean, mask=valid2d)


class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xd = x.detach()
        M, N = xd.shape
        xc = xd.contiguous()
        out = torch.empty((M, N), device=xc.device, dtype=xc.dtype)
        BN = triton.next_power_of_2(N)
        BM = 32
        grid = (triton.cdiv(M, BM),)
        _softmax_row_tile[grid](xc, out, M, N, BM=BM, BN=BN, num_warps=4)
        return out
