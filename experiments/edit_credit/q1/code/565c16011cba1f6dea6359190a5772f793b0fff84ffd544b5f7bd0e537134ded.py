import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embed_gt_kernel(emb_ptr, idx_ptr, out_ptr,
                      embedding_dim, total,
                      BLOCK_D: tl.constexpr, BLOCK_R: tl.constexpr):
    pid_r = tl.program_id(0)
    pid_d = tl.program_id(1)

    d0 = pid_d * BLOCK_D
    d_offs = d0 + tl.arange(0, BLOCK_D)
    d_mask = d_offs < embedding_dim

    r0 = pid_r * BLOCK_R
    for i in range(0, BLOCK_R):
        r = r0 + i
        r_mask = r < total
        idx = tl.load(idx_ptr + r, mask=r_mask, other=0)
        base = idx.to(tl.int64) * embedding_dim
        offs = base + d_offs
        mask = r_mask & d_mask
        v = tl.load(emb_ptr + offs, mask=mask, other=0.0)
        res = (v > 0.5).to(tl.int8)
        tl.store(out_ptr + r * embedding_dim + d_offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, padding_idx):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.padding_idx = padding_idx
        self.register_buffer("emb", torch.empty(num_embeddings, embedding_dim, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty(x.shape + (self.embedding_dim,), dtype=torch.bool, device=x.device)
        total = x.numel()
        if total == 0:
            return out
        BLOCK_D = triton.next_power_of_2(self.embedding_dim)
        BLOCK_R = 8
        grid = (triton.cdiv(total, BLOCK_R), triton.cdiv(self.embedding_dim, BLOCK_D))
        _embed_gt_kernel[grid](self.emb, x, out, self.embedding_dim, total,
                               BLOCK_D=BLOCK_D, BLOCK_R=BLOCK_R)
        return out
