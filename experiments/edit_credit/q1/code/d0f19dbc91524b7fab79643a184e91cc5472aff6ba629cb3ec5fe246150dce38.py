import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cosine_sim_kernel(X1, X2, OUT,
                       embedding_dim,
                       BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < embedding_dim
    a = tl.load(X1 + row * embedding_dim + offs, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(X2 + row * embedding_dim + offs, mask=mask, other=0.0).to(tl.float32)
    dot = tl.sum(a * b)
    denom = tl.sqrt(tl.sum(a * a)) * tl.sqrt(tl.sum(b * b))
    res = dot / tl.where(denom == 0, 1.0, denom)
    tl.store(OUT + row, res)


@triton.jit
def _self_equal_flag_kernel(OUT, FLAG, batch_size, BLOCK_R: tl.constexpr):
    # In-kernel equivalent of torch.equal(OUT, OUT): reduce elementwise
    # self-equality across every row into a single integer flag (1 == True).
    blk_start = tl.program_id(0)
    # single-block reduction over all rows; batch_size <= BLOCK_R grid-strided
    all_equal = tl.full((1,), 1, tl.int32)
    for start in tl.range(0, batch_size, BLOCK_R):
        offs = start + tl.arange(0, BLOCK_R)
        m = offs < batch_size
        val = tl.load(OUT + offs, mask=m, other=0.0)
        self_eq_bit = (val == val).to(tl.int32)          # 1 for finite self-equal
        present_or_selfeq = tl.where(m, self_eq_bit, 1)  # ignore OOB lanes
        lane_ok = tl.min(present_or_selfeq)              # 0 if any mismatch lane
        all_equal = tl.minimum(all_equal, lane_ok)
    tl.store(FLAG, all_equal)


class ModelNew(nn.Module):
    def __init__(self, batch_size, embedding_dim):
        super().__init__()
        self.batch_size = batch_size
        self.embedding_dim = embedding_dim

    def forward(self, x1, x2):
        B = x1.shape[0]
        D = x1.shape[1]
        out = torch.empty((B,), device=x1.device, dtype=torch.float32)
        flag = torch.empty((1,), device=x1.device, dtype=torch.int32)
        BLOCK_SIZE = triton.next_power_of_2(D)
        _cosine_sim_kernel[(B,)](x1, x2, out, D, BLOCK_SIZE=BLOCK_SIZE)
        _self_equal_flag_kernel[(1,)](out, flag, B, BLOCK_R=max(B, 1))
        equality = bool(flag.item())
        return out, equality
