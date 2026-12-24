import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gt_embedding_kernel(
    weight_ptr,      # *fp32 [num_embeddings, embedding_dim]
    indices_ptr,     # *int64 [B, S]
    out_ptr,         # *i1   [B, S, embedding_dim]
    num_embeddings,
    embedding_dim,
    BLOCK_DIM: tl.constexpr,
):
    row = tl.program_id(0)  # one program per (b, s) index
    idx = tl.load(indices_ptr + row)

    base = weight_ptr + idx.to(tl.int64) * embedding_dim
    offs = tl.arange(0, BLOCK_DIM)
    mask = offs < embedding_dim
    w = tl.load(base + offs, mask=mask)

    out_off = row * embedding_dim + offs
    tl.store(out_ptr + out_off, w > 0.5, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, padding_idx):
        super().__init__()
        self.embedding = nn.Embedding(
            num_embeddings, embedding_dim, padding_idx=padding_idx
        )
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.padding_idx = padding_idx

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, S = x.shape
        D = self.embedding_dim

        weight = self.embedding.weight
        if weight.dtype != torch.float32:
            weight = weight.to(torch.float32)
        idx = x.contiguous()

        out = torch.empty((B, S, D), dtype=torch.bool, device=x.device)

        BLOCK_DIM = triton.next_power_of_2(D)
        _gt_embedding_kernel[(B * S,)](
            weight,
            idx,
            out,
            self.num_embeddings,
            D,
            BLOCK_DIM=BLOCK_DIM,
        )
        return out
