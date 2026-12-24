import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embed_gt_kernel(embed_ptr, idx_ptr, out_ptr,
                      embedding_dim, total,
                      BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total
    row = offs // embedding_dim
    d = offs - row * embedding_dim
    idx = tl.load(idx_ptr + row, mask=mask, other=0)
    vals = tl.load(embed_ptr + idx * embedding_dim + d, mask=mask, other=0.0)
    res = vals > 0.5
    tl.store(out_ptr + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, padding_idx):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim, padding_idx=padding_idx)
        self.embedding_dim = embedding_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty(x.shape + (self.embedding_dim,), dtype=torch.bool, device=x.device)
        total = out.numel()
        if total == 0:
            return out
        BLOCK = 256
        grid = (triton.cdiv(total, BLOCK),)
        _embed_gt_kernel[grid](
            self.embedding.weight, x, out,
            self.embedding_dim, total,
            BLOCK=BLOCK,
        )
        return out
