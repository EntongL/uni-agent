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
    n_rows,
    n_pad,             # n_rows rounded up to a multiple of num_programs(0)
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    npg = tl.num_programs(0)

    d = tl.arange(0, BLOCK)
    dmask = d < embedding_dim

    for base in tl.range(pid, n_pad, npg):
        if base < n_rows:
            idx = tl.load(indices_ptr + base)
            idx_ok = (idx >= 0) & (idx < num_embeddings)

            val = tl.load(weight_ptr + idx * embedding_dim + d,
                          mask=dmask & idx_ok, other=0.0)
            res = val > 0.5
            tl.store(out_ptr + base * embedding_dim + d, res, mask=dmask)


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
        # fixed grid of 256 programs (<= 65535); loop tiles via tl.num_programs(0)
        grid = (256,)
        n_pad = ((n_rows + 255) // 256) * 256
        _emb_gt_kernel[grid](
            weight,
            x,
            out,
            self.num_embeddings,
            seq_len,
            embedding_dim,
            n_rows,
            n_pad,
            BLOCK=BLOCK,
            num_warps=4,
        )
        return out
