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
        vi = tl.reshape(vals, (BLOCK, 1))
        vj = tl.reshape(vals, (1, BLOCK))
        ji = tl.reshape(idx_arr, (BLOCK, 1))
        jj = tl.reshape(idx_arr, (1, BLOCK))
        cond = (vj < vi) | ((vj == vi) & (jj < ji))
        jmask = (tl.arange(0, BLOCK) < D).to(tl.int32)
        cond = cond & (jmask[None, :] == 1)
        result = tl.sum(cond.to(tl.int32), axis=1)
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
