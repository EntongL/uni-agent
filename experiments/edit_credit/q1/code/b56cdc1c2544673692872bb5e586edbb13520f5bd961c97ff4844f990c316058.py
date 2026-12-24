import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_abs_kernel(
    x_ptr, table_ptr, out_ptr,
    seq_len, embedding_dim,
    BLOCK_SEQ: tl.constexpr,
    BLOCK_DIM: tl.constexpr,
):
    pid = tl.program_id(0)
    seq_off = pid * BLOCK_SEQ + tl.arange(0, BLOCK_SEQ)
    dim_off = tl.arange(0, BLOCK_DIM)
    seq_mask = seq_off < seq_len
    idx = tl.load(x_ptr + seq_off, mask=seq_mask, other=0)
    vals = tl.load(table_ptr + idx[:, None] * embedding_dim + dim_off[None, :])
    tl.store(out_ptr + seq_off[:, None] * embedding_dim + dim_off[None, :],
             tl.abs(vals), mask=seq_mask[:, None])


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.table = torch.empty(num_embeddings, embedding_dim, dtype=torch.float32)

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty(x.shape[0], self.embedding_dim,
                          dtype=torch.float32, device=x.device)
        seq_len = x.shape[0]
        BLOCK_DIM = triton.next_power_of_2(self.embedding_dim)
        BLOCK_SEQ = 32
        grid = (seq_len // BLOCK_SEQ + (1 if seq_len % BLOCK_SEQ else 0),)
        _embedding_abs_kernel[grid](
            x, self.table, out,
            seq_len, self.embedding_dim,
            BLOCK_SEQ=BLOCK_SEQ, BLOCK_DIM=BLOCK_DIM,
        )
        return out
