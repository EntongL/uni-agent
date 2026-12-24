import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embed_gt_kernel(emb_ptr, idx_ptr, out_ptr,
                     num_embeddings, embedding_dim,
                     idx_numel,
                     BLOCK_E: tl.constexpr, BLOCK_D: tl.constexpr):
    pid_e = tl.program_id(0)
    pid_d = tl.program_id(1)

    d_off = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    d_mask = d_off < embedding_dim

    e0 = pid_e * BLOCK_E
    e_last = tl.minimum(e0 + BLOCK_E, idx_numel)

    for e in range(e0, e_last):
        idx = tl.load(idx_ptr + e)
        emb_row = emb_ptr + idx * embedding_dim
        vals = tl.load(emb_row + d_off, mask=d_mask, other=0.0)
        res = vals > 0.5
        tl.store(out_ptr + e * embedding_dim + d_off, res, mask=d_mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, padding_idx):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim, padding_idx=padding_idx)
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.padding_idx = padding_idx

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        out = torch.empty(x.shape + (self.embedding_dim,),
                          dtype=torch.bool, device=x.device)
        emb = self.embedding.weight
        idx_numel = x.numel()
        if idx_numel == 0:
            return out
        BLOCK_E = 16
        BLOCK_D = 128
        grid = (triton.cdiv(idx_numel, BLOCK_E), triton.cdiv(self.embedding_dim, BLOCK_D))
        _embed_gt_kernel[grid](emb, x, out,
                               self.num_embeddings, self.embedding_dim,
                               idx_numel,
                               BLOCK_E=BLOCK_E, BLOCK_D=BLOCK_D)
        return out
