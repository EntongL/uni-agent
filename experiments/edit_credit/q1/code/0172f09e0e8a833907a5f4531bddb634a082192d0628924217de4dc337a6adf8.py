import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _emb_gt_kernel(W, X, OUT, E, D, BLOCK_E: tl.constexpr, BLOCK_D: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1)

    idx = tl.load(X + row)

    offs_e = tl.arange(0, BLOCK_E)
    offs_d = col * BLOCK_D + tl.arange(0, BLOCK_D)
    dmask = offs_d < D

    vals = tl.load(W + idx * E + offs_e * D + offs_d, mask=dmask, other=0.0)
    res = (vals > 0.5).to(tl.int8)
    tl.store(OUT + row * D + offs_d, res, mask=dmask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, padding_idx):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.padding_idx = padding_idx
        self.embedding = nn.Embedding(num_embeddings, embedding_dim, padding_idx=padding_idx)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        E = self.num_embeddings
        D = self.embedding_dim
        N = x.numel()
        out = torch.empty(N, dtype=torch.bool, device=x.device)
        W = self.embedding.weight
        BLOCK_D = triton.next_power_of_2(D)
        grid = (N, D // BLOCK_D)
        _emb_gt_kernel[grid](W, x, out, E, D, 1, BLOCK_D)
        return out.view(x.shape)
