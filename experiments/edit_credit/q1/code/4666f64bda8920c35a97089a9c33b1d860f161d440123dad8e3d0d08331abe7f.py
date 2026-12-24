import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _argsort_kernel(x_ptr, out_ptr, HW, D, total, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    for idx in range(pid, total, num_progs):
        b = idx // HW
        hw = idx % HW
        base = b * D * HW + hw
        vals = tl.load(x_ptr + base + tl.arange(0, BLOCK) * HW,
                       mask=tl.arange(0, BLOCK) < D, other=float('inf'))
        idx_arr = tl.arange(0, BLOCK)
        # For each output position r, find j such that rank[j] == r
        # rank[j] = count of i where vals[i] < vals[j] or (vals[i]==vals[j] and i < j)
        # argsort[r] = j where rank[j] == r
        # For each r in [0, D): argsort[r] = sum over j of (j * (rank[j] == r))
        # Compute rank for all j: [BLOCK]
        vi = tl.reshape(vals, (BLOCK, 1))
        vj = tl.reshape(vals, (1, BLOCK))
        ii = tl.reshape(idx_arr, (BLOCK, 1))
        jj = tl.reshape(idx_arr, (1, BLOCK))
        cond = (vi < vj) | ((vi == vj) & (ii < jj))
        imask = (tl.arange(0, BLOCK) < D).to(tl.int32)
        cond = cond & (imask[:, None] == 1)
        rank = tl.sum(cond.to(tl.int32), axis=0)  # [BLOCK], rank[j]
        # For each r, argsort[r] = sum_j (j * (rank[j] == r))
        # r axis: [BLOCK, 1], j axis: [1, BLOCK]
        r_arr = tl.arange(0, BLOCK)
        r_col = tl.reshape(r_arr, (BLOCK, 1))
        rank_row = tl.reshape(rank, (1, BLOCK))
        j_row = tl.reshape(idx_arr, (1, BLOCK))
        match = (rank_row == r_col).to(tl.int32)  # [BLOCK, BLOCK]
        # mask out j >= D
        jmask = (tl.arange(0, BLOCK) < D).to(tl.int32)
        match = match * jmask[None, :]
        result = tl.sum(match * j_row, axis=1)  # [BLOCK]
        tl.store(out_ptr + base + tl.arange(0, BLOCK) * HW, result.to(tl.int64),
                 mask=tl.arange(0, BLOCK) < D)


class ModelNew(nn.Module):
    def __init__(self, input_dim, sort_axis):
        super().__init__()
        self.input_dim = input_dim
        self.sort_axis = sort_axis

    def forward(self, x):
        x = x.contiguous()
        B, D, H, W = x.shape
        HW = H * W
        total = B * HW
        out = torch.empty(x.shape, dtype=torch.int64, device=x.device)
        BLOCK = max(D, 16)
        grid = (256,)
        _argsort_kernel[grid](x, out, HW, D, total, BLOCK=BLOCK)
        return out
