import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _emb_gt_kernel(table_ptr, idx_ptr, out_ptr,
                   D, N,
                   BLOCK_D: tl.constexpr):
    row = tl.program_id(0)
    offs_d = tl.arange(0, BLOCK_D)
    mask = offs_d < D
    idx = tl.load(idx_ptr + row)
    vals = tl.load(table_ptr + idx * D + offs_d, mask=mask)
    out = (vals > 0.5)
    tl.store(out_ptr + row * D + offs_d, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, padding_idx):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim, padding_idx=padding_idx)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        N = x.numel()
        D = self.embedding.embedding_dim
        table = self.embedding.weight
        out = torch.empty((N, D), dtype=torch.bool, device=x.device)
        BLOCK_D = triton.next_power_of_2(D)
        _emb_gt_kernel[(N,)](table, x, out, D, N, BLOCK_D=BLOCK_D)
        return out.view(*x.shape, D)
