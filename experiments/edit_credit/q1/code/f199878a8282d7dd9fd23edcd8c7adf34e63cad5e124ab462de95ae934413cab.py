import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embed_gt_kernel(idx_ptr, w_ptr, out_ptr,
                     N, D,
                     BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr):
    row = tl.program_id(0)
    dtile = tl.program_id(1)

    idx = tl.load(idx_ptr + row)
    d = dtile * BLOCK_D + tl.arange(0, BLOCK_D)
    mask_d = d < D
    val = tl.load(w_ptr + idx * D + d, mask=mask_d, other=0.0)
    res = val > 0.5
    tl.store(out_ptr + row * D + d, res, mask=mask_d)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, padding_idx):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim,
                                      padding_idx=padding_idx)
        self.D = embedding_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.embedding.weight
        idx = x.reshape(-1).to(torch.int64)
        N = idx.numel()
        D = self.D
        out = torch.empty((N, D), device=w.device, dtype=torch.bool)
        BLOCK_D = 128
        grid = (N, triton.cdiv(D, BLOCK_D))
        _embed_gt_kernel[grid](idx, w, out, N, D,
                               BLOCK_N=1, BLOCK_D=BLOCK_D)
        return out.view(*x.shape, D)
