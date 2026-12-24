import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embed_gt_kernel(embed_ptr, idx_ptr, out_ptr,
                      embedding_dim, idx_numel,
                      BLOCK_D: tl.constexpr, BLOCK_I: tl.constexpr):
    pid = tl.program_id(0)
    idx_off = pid * BLOCK_I + tl.arange(0, BLOCK_I)
    d_off = tl.arange(0, BLOCK_D)
    idx = tl.load(idx_ptr + idx_off)
    rows = embed_ptr + idx[:, None] * embedding_dim
    vals = tl.load(rows + d_off[None, :])
    mask = idx_off[:, None] < idx_numel
    res = vals > 0.5
    out_off = idx_off[:, None] * embedding_dim + d_off[None, :]
    tl.store(out_ptr + out_off, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, padding_idx):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim, padding_idx=padding_idx)
        self.embedding_dim = embedding_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty(x.shape + (self.embedding_dim,), dtype=torch.bool, device=x.device)
        if out.numel() == 0:
            return out
        BLOCK_D = triton.next_power_of_2(self.embedding_dim)
        BLOCK_I = 128
        grid = (triton.cdiv(x.numel(), BLOCK_I),)
        _embed_gt_kernel[grid](
            self.embedding.weight, x, out,
            self.embedding_dim, x.numel(),
            BLOCK_D=BLOCK_D, BLOCK_I=BLOCK_I,
        )
        return out
