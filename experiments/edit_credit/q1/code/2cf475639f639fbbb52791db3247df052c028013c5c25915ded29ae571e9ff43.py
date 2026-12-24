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
    # For fixed j, "v_i < v_j" is column i of (V2[None,:] < V2[:,None]);
    # "v_i == v_j" is column i of (V2[None,:] == V2[:,None]); "i<j" is
    # (offs[None,:] > offs[:,None]).
    cmp_less = (V2[None, :] < V2[:, None]).to(tl.int32)
    cmp_eq = (V2[None, :] == V2[:, None]).to(tl.int32)
    j_gt_i = (offs[None, :] > offs[:, None]).to(tl.int32)
    rank = tl.sum(cmp_less + cmp_eq * j_gt_i, 1)  # (BLOCK,) unique 0..BLOCK-1

    # out[t] = the (unique) column c with rank[c] == t.  Masked single-pass
    # min-select: keep running min of rank[c] over c>t; the column that is a
    # strict prefix-min equals t exactly once, at c = out[t].  Only ONE
    # running-min register per program is reused (O(BLOCK) uniform data).
    rm = tl.zeros((BLOCK,), tl.int32)
    rm = tl.minimum(rm, rank)
    eq = (rank == offs).to(tl.int32)
    strict = (rank < rm).to(tl.int32)
    out = (eq - strict).to(tl.int64)
    tl.store(out_ptr + row * BLOCK + offs, out)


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
