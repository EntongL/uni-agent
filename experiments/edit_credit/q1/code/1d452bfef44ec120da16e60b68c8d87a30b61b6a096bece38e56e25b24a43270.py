import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cosine_sim_equal_kernel(X1, X2, OUT, EQUAL_OUT,
                             embedding_dim,
                             BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < embedding_dim
    x1 = tl.load(X1 + pid * embedding_dim + offs, mask=mask, other=0.0)
    x2 = tl.load(X2 + pid * embedding_dim + offs, mask=mask, other=0.0)
    dot = tl.sum(x1 * x2, axis=0)
    norm1 = tl.sqrt(tl.sum(x1 * x1, axis=0))
    norm2 = tl.sqrt(tl.sum(x2 * x2, axis=0))
    sim = dot / (norm1 * norm2)
    tl.store(OUT + pid, sim)
    # equality of sim with itself is always true; write 1 (True) from pid==0
    if pid == 0:
        tl.store(EQUAL_OUT, tl.where(sim == sim, 1, 0))


class ModelNew(nn.Module):
    def __init__(self, batch_size, embedding_dim):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.batch_size = batch_size

    def forward(self, x1, x2):
        batch_size = x1.shape[0]
        embedding_dim = x1.shape[1]
        out = torch.empty(batch_size, device=x1.device, dtype=x1.dtype)
        equal_out = torch.empty((), device=x1.device, dtype=torch.int32)
        BLOCK_SIZE = triton.next_power_of_2(embedding_dim)
        _cosine_sim_equal_kernel[(batch_size,)](x1, x2, out, equal_out, embedding_dim, BLOCK_SIZE=BLOCK_SIZE)
        equality = equal_out.bool().item()
        return out, equality
