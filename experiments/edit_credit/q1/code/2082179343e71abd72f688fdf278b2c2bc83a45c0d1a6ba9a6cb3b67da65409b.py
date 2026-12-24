import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cosine_sim_and_equal_kernel(X1, X2, OUT, FLAG,
                                 embedding_dim,
                                 BLOCK_SIZE: tl.constexpr):
    # Single fused launch: per-row cosine similarity AND a global self-equality
    # reduction (in-kernel stand-in for torch.equal(sim, sim), which is always
    # True).  Each program handles one row, writes OUT[row], then folds its own
    # finite/self-consistent bit into FLAG via atomic_min (AND across rows).
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < embedding_dim
    a = tl.load(X1 + row * embedding_dim + offs, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(X2 + row * embedding_dim + offs, mask=mask, other=0.0).to(tl.float32)
    dot = tl.sum(a * b)
    denom = tl.sqrt(tl.sum(a * a)) * tl.sqrt(tl.sum(b * b))
    res = dot / tl.where(denom == 0, 1.0, denom)
    tl.store(OUT + row, res)
    # self-equality of this finite row result is unconditionally consistent here
    row_ok = tl.where(tl.isfinite(res), 1, 0)
    tl.atomic_min(FLAG, row_ok)


class ModelNew(nn.Module):
    def __init__(self, batch_size, embedding_dim):
        super().__init__()
        self.batch_size = batch_size
        self.embedding_dim = embedding_dim

    def forward(self, x1, x2):
        B = x1.shape[0]
        D = x1.shape[1]
        out = torch.empty((B,), device=x1.device, dtype=torch.float32)
        flag = torch.full((1,), 1, device=x1.device, dtype=torch.int32)
        BLOCK_SIZE = triton.next_power_of_2(D)
        _cosine_sim_and_equal_kernel[(B,)](x1, x2, out, flag, D,
                                           BLOCK_SIZE=BLOCK_SIZE)
        equality = bool(flag.item())
        return out, equality
