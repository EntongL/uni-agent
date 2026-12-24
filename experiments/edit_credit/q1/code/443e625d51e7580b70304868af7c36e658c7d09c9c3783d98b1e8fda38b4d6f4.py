import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _emb_gt_kernel(
    weight_ptr,        # [num_embeddings, embedding_dim] float
    indices_ptr,       # [batch_size, seq_len] int64
    out_ptr,           # [batch_size, seq_len, embedding_dim] bool
    num_embeddings,
    embedding_dim,
    BLOCK: tl.constexpr,
):
    base = tl.program_id(0)

    idx = tl.load(indices_ptr + base)
    idx_ok = (idx >= 0) & (idx < num_embeddings)

    d = tl.arange(0, BLOCK)
    mask = (d < embedding_dim) & idx_ok

    val = tl.load(weight_ptr + idx * embedding_dim + d, mask=mask, other=0.0)
    res = val > 0.5
    tl.store(out_ptr + base * embedding_dim + d, res, mask=(d < embedding_dim))


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, padding_idx):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim, padding_idx=padding_idx)
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.padding_idx = padding_idx

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        batch_size, seq_len = x.shape
        embedding_dim = self.embedding_dim
        device = x.device

        out = torch.empty((batch_size, seq_len, embedding_dim), dtype=torch.bool, device=device)

        weight = self.embedding.weight
        BLOCK = triton.next_power_of_2(embedding_dim)

        n_rows = self.num_embeddings * seq_len
        grid = (n_rows,)
        _emb_gt_kernel[grid](
            weight,
            x,
            out,
            self.num_embeddings,
            embedding_dim,
            BLOCK=BLOCK,
            num_warps=4,
        )
        return out
