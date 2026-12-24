import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_gt_kernel(
    emb_ptr,           # *fp32  [num_embeddings, embedding_dim]
    idx_ptr,           # *int64 [batch, seq]
    out_ptr,           # *i1    [batch, seq, embedding_dim]
    batch, seq,
    num_embeddings,
    embedding_dim,
    BLOCK_DIM: tl.constexpr,
):
    row = tl.program_id(0)
    d = tl.arange(0, BLOCK_DIM)
    dmask = d < embedding_dim

    token = row % seq
    b = row // seq
    idx = tl.load(idx_ptr + b * seq + token)

    val = tl.load(emb_ptr + idx * embedding_dim + d, mask=dmask, other=0.0)
    res = val > 0.5
    tl.store(out_ptr + row * embedding_dim + d, res, mask=dmask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, padding_idx):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.padding_idx = padding_idx
        self.embedding = nn.Embedding(num_embeddings, embedding_dim, padding_idx=padding_idx)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, seq = x.shape
        emb_dim = self.embedding_dim
        emb_weight = self.embedding.weight

        out = torch.empty((batch, seq, emb_dim), dtype=torch.bool, device=x.device)

        BLOCK_DIM = triton.next_power_of_2(emb_dim)
        total = batch * seq
        grid = (total,)
        _embedding_gt_kernel[grid](
            emb_weight, x, out,
            batch, seq,
            self.num_embeddings,
            emb_dim,
            BLOCK_DIM=BLOCK_DIM,
        )
        return out
