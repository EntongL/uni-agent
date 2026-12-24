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
    seq_len,
    embedding_dim,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)

    n_rows = num_embeddings * seq_len
    start = pid * BLOCK
    end = tl.minimum(start + BLOCK, n_rows)

    for base in tl.range(start, end, 1):
        emb = base // seq_len
        s = base % seq_len

        idx = tl.load(indices_ptr + emb * seq_len + s)

        d = tl.arange(0, BLOCK)
        mask = d < embedding_dim

        val = tl.load(weight_ptr + idx * embedding_dim + d, mask=mask, other=0.0)
        res = val > 0.5
        tl.store(out_ptr + base * embedding_dim + d, res, mask=mask)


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
        # fixed grid of 256 programs, loop tiles with tl.num_programs(0)
        grid = (256,)
        _emb_gt_kernel[grid](
            weight,
            x,
            out,
            self.num_embeddings,
            seq_len,
            embedding_dim,
            BLOCK=BLOCK,
            num_warps=4,
        )
        return out
