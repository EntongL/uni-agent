import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embed_gt_kernel(
    weight_ptr,          # [num_embeddings, embedding_dim] float32
    idx_ptr,             # [batch, seq] int64
    out_ptr,             # [batch, seq, embedding_dim] bool
    embedding_dim,
    total,               # batch * seq
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < embedding_dim

    idx = tl.load(idx_ptr + row)
    base = weight_ptr + idx.to(tl.int64) * embedding_dim
    val = tl.load(base + offs, mask=mask)

    out = (val > 0.5).to(tl.int8)
    tl.store(out_ptr + row * embedding_dim + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, padding_idx):
        super().__init__()
        self.embedding = nn.Embedding(
            num_embeddings, embedding_dim, padding_idx=padding_idx
        )
        self.embedding_dim = embedding_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weight = self.embedding.weight
        shape = x.shape
        flat_idx = x.reshape(-1)
        out = torch.empty(
            shape + (self.embedding_dim,),
            dtype=torch.bool,
            device=x.device,
        )
        total = flat_idx.numel()
        if total > 0:
            BLOCK = triton.next_power_of_2(self.embedding_dim)
            _embed_gt_kernel[(total,)](
                weight,
                flat_idx,
                out,
                self.embedding_dim,
                total,
                BLOCK=BLOCK,
            )
        return out
