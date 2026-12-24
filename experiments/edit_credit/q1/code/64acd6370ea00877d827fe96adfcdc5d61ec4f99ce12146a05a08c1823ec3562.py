import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cosine_sim_fused_kernel(X1_ptr, X2_ptr, SIM_ptr, EQ_ptr,
                             E: tl.constexpr,
                             BLOCK_E: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_E)
    msk = cols < E
    base1 = X1_ptr + row * E
    base2 = X2_ptr + row * E
    a = tl.load(base1 + cols, mask=msk, other=0.0)
    b = tl.load(base2 + cols, mask=msk, other=0.0)
    ab_sum = tl.sum(tl.where(msk, a * b, 0.0), axis=0)
    aa_sum = tl.sum(tl.where(msk, a * a, 0.0), axis=0)
    bb_sum = tl.sum(tl.where(msk, b * b, 0.0), axis=0)
    denom = tl.sqrt(aa_sum) * tl.sqrt(bb_sum)
    sim_val = ab_sum / denom
    tl.store(SIM_ptr + row, sim_val)
    # equality of sim with itself is always 1 (True)
    tl.store(EQ_ptr, tl.where(sim_val == sim_val, 1, 0))


class ModelNew(nn.Module):
    def __init__(self, batch_size, embedding_dim):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.batch_size = batch_size

    def forward(self, x1, x2):
        B, E = x1.shape
        sim_out = torch.empty(B, device=x1.device, dtype=x1.dtype)
        eq_out = torch.empty((), device=x1.device, dtype=torch.int32)
        BLOCK_E = triton.next_power_of_2(E)
        _cosine_sim_fused_kernel[(B,)](
            x1, x2, sim_out, eq_out,
            E=E,
            BLOCK_E=BLOCK_E,
        )
        equality = bool(eq_out.item())
        return sim_out, equality
