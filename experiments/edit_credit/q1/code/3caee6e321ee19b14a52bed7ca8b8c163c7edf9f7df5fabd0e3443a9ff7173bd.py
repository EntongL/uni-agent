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
    # self-equality over every row into a single integer flag (1 == True).
    offs = tl.arange(0, BLOCK_R)
    # grid-stride so it works for any batch_size; single program reduces all rows.
    acc_val = tl.full((), 1, tl.int32)  # scalar accumulator
    for start in range(0, batch_size, BLOCK_R):
        row_off = start + offs
        m = row_off < batch_size
        val = tl.load(OUT + row_off, mask=m, other=0.0)
        bit = tl.where(m & (val == val), 1, 0)      # self-equal present lanes -> 1
        acc_val = tl.minimum(acc_val, tl.min(bit))  # scalar AND over this tile
    tl.store(FLAG + 0, acc_val)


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
        BLOCK_R = triton.next_power_of_2(B)
        _self_equal_flag_kernel[(1,)](out, flag, B, BLOCK_R=BLOCK_R)
        equality = bool(flag.item())
        return out, equality
