import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ge_mask_kernel(x_ptr, thr, out_ptr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    val = tl.load(x_ptr + row * BLOCK + offs)
    res = (val >= thr).to(tl.int8)
    tl.store(out_ptr + row * BLOCK + offs, res)


@triton.jit
def _argsort_kernel(x_ptr, out_ptr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    v = tl.load(x_ptr + row * BLOCK + offs).to(tl.float32)
    V2 = tl.reshape(v, (1, BLOCK))

    # Stable ascending rank: r_j = #{i: v_i < v_j} + #{i<j: v_i == v_j}.
    # For a fixed j, "v_i < v_j" is column i of (V2[None,:] < V2[:,None]);
    # "v_i == v_j" is column i of (V2[None,:] == V2[:,None]); "i<j" is
    # (i_row < j_col) == (j_row > i_col) == (offs[None,:] > offs[:,None]).
    cmp_less = (V2[None, :] < V2[:, None]).to(tl.int32)
    cmp_eq = (V2[None, :] == V2[:, None]).to(tl.int32)
    j_gt_i = (offs[None, :] > offs[:, None]).to(tl.int32)
    rank = tl.sum(cmp_less + cmp_eq * j_gt_i, 1)
    rank = tl.reshape(rank, (BLOCK,))

    # ranks are a permutation of 0..BLOCK-1. Scan for target t: the column
    # whose rank equals t holds the original position at sorted rank t.
    # tl.argmax with tie_break_left returns the unique matching column.
    rmask = tl.full((BLOCK,), -2147483647, tl.int32)
    out = tl.zeros((BLOCK,), tl.int32)
    for t in range(0, BLOCK):
        m = (rank == t).to(tl.int32) * tl.full((BLOCK,), 2147483647, tl.int32)
        m = tl.maximum(m, rmask)
        col = tl.argmax(m, 0)
        out = tl.where(offs == t, col, out)
        rmask = m
    tl.store(out_ptr + row * BLOCK + offs, out.to(tl.int64))


class ModelNew(nn.Module):
    def __init__(self, threshold):
        super().__init__()
        self.threshold = threshold

    def forward(self, x):
        x = x.contiguous()
        N = x.shape[-1]
        B = x.numel() // N
        mask = torch.empty((B, N), dtype=torch.int8, device=x.device)
        idx = torch.empty((B, N), dtype=torch.int64, device=x.device)
        _ge_mask_kernel[(B,)](x, self.threshold, mask, BLOCK=N)
        _argsort_kernel[(B,)](x, idx, BLOCK=N)
        return mask, idx
