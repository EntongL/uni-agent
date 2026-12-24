import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embed_tanh_gather(W, ids, out, L, D, ROWS_PER_PROG, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    base_pos = pid * ROWS_PER_PROG

    pos_offs = tl.arange(0, ROWS_PER_PROG)
    d_offs = tl.arange(0, BLOCK_SIZE)
    pos_mask = pos_offs < L
    d_mask = d_offs < D

    ids = tl.load(ids + base_pos + pos_offs, mask=pos_mask, other=0)
    ids = ids.to(tl.int64)

    wptrs = W + ids[:, None] * D + d_offs[None, :]
    load_mask = pos_mask[:, None] & d_mask[None, :]
    vals = tl.load(wptrs, mask=load_mask, other=0.0)

    s = tl.sigmoid(2.0 * vals)
    res = 2.0 * s - 1.0

    optrs = out + (base_pos + pos_offs)[:, None] * D + d_offs[None, :]
    tl.store(optrs, res, mask=load_mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings: int, embedding_dim: int, input_length: int):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.input_length = input_length
        self.embedding_dim = embedding_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weight = self.embedding.weight
        B = x.shape[0]
        L = self.input_length
        D = self.embedding_dim

        ids = x.reshape(-1).contiguous().to(torch.int64)
        out = torch.empty((B, L, D), device=x.device, dtype=weight.dtype)

        BLOCK_SIZE = triton.next_power_of_2(D)
        ROWS_PER_PROG = max(1, (L + BLOCK_SIZE - 1) // BLOCK_SIZE)
        grid = ((L + ROWS_PER_PROG - 1) // ROWS_PER_PROG,)

        _embed_tanh_gather[grid](
            weight, ids, out, L, D, ROWS_PER_PROG,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
