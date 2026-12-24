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
        # Compute rank of each element j:
        # rank[j] = number of i where vals[i] < vals[j] or (vals[i] == vals[j] and i < j)
        vi = tl.reshape(vals, (BLOCK, 1))  # [BLOCK, 1] - i axis
        vj = tl.reshape(vals, (1, BLOCK))  # [1, BLOCK] - j axis
        ii = tl.reshape(idx_arr, (BLOCK, 1))
        jj = tl.reshape(idx_arr, (1, BLOCK))
        cond = (vi < vj) | ((vi == vj) & (ii < jj))
        imask = (tl.arange(0, BLOCK) < D).to(tl.int32)
        cond = cond & (imask[:, None] == 1)
        rank = tl.sum(cond.to(tl.int32), axis=0)  # [BLOCK]
        # Now scatter: out[rank[j]] = j
        # For each j in [0, D), store j at position rank[j]
        # out[base + rank[j] * HW] = j
        # We need to do this element by element or use a gather/scatter
        # Since D is small, we can loop
        for j in tl.range(0, BLOCK):
            if j < D:
                tl.store(out_ptr + base + rank[j] * HW, j.to(tl.int64))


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
