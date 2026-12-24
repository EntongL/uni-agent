import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _argsort_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    # x shape: [B, D, H, W]; sort along dim=1 (D)
    # out has same shape, values are indices in [0, D)
    # Each program handles one (b, h, w) column of length D
    # D is small (input_dim=3), so load the whole column
    b = tl.program_id(0)
    hw = tl.program_id(1)
    # total H*W elements per (b); hw indexes into H*W
    # x layout: [B, D, H, W] contiguous
    # offset for element (b, d, h, w) = b*D*H*W + d*H*W + h*W + w
    # We don't know H,W separately but H*W = total // (B*D)
    # Use strides passed implicitly: H*W = HW, W = W
    # Simpler: pass HW and W as args
    pass


@triton.jit
def _argsort_kernel2(x_ptr, out_ptr, HW, W, D, BLOCK: tl.constexpr):
    b = tl.program_id(0)
    hw = tl.program_id(1)
    h = hw // W
    w = hw % W
    # load D values for this (b, h, w)
    # offset(d) = b*D*HW + d*HW + hw
    base = b * D * HW + hw
    vals = tl.load(x_ptr + base + tl.arange(0, BLOCK) * HW, mask=tl.arange(0, BLOCK) < D, other=float('inf'))
    # argsort: for each position i, count how many j have vals[j] < vals[i], plus tie-break by index
    # result[i] = number of j such that (vals[j] < vals[i]) or (vals[j] == vals[i] and j < i)
    idx = tl.arange(0, BLOCK)
    # vals[i] vs vals[j]: we want for each i, count of j where vals[j] < vals[i] or (vals[j]==vals[i] and j<i)
    # Build a matrix: for each (i, j) pair
    vi = tl.reshape(vals, (BLOCK, 1))  # [BLOCK, 1]
    vj = tl.reshape(vals, (1, BLOCK))  # [1, BLOCK]
    ji = tl.reshape(idx, (BLOCK, 1))
    jj = tl.reshape(idx, (1, BLOCK))
    # condition: vj < vi OR (vj == vi AND jj < ji)
    cond = (vj < vi) | ((vj == vi) & (jj < ji))
    # mask out j >= D
    jmask = (tl.arange(0, BLOCK) < D).to(tl.int32)
    cond = cond & (jmask[None, :] == 1)
    result = tl.sum(cond.to(tl.int32), axis=1)
    # store
    out_base = b * D * HW + hw
    tl.store(out_ptr + out_base + tl.arange(0, BLOCK) * HW, result, mask=tl.arange(0, BLOCK) < D)


class ModelNew(nn.Module):
    def __init__(self, input_dim, sort_axis):
        super().__init__()
        self.input_dim = input_dim
        self.sort_axis = sort_axis

    def forward(self, x):
        x = x.contiguous()
        B, D, H, W = x.shape
        HW = H * W
        out = torch.empty_like(x)
        BLOCK = max(D, 16)
        grid = (B, HW)
        _argsort_kernel2[grid](x, out, HW, W, D, BLOCK=BLOCK)
        return out
