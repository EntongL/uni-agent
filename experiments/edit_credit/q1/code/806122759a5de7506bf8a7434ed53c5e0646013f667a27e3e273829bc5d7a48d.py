import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _emb_gt_kernel(W, X, OUT, E, D, BLOCK_D: tl.constexpr):
    row = tl.program_id(0)
    idx = tl.load(X + row)
    offs_d = tl.arange(0, BLOCK_D)
    dmask = offs_d < D
    vals = tl.load(W + idx * D + offs_d, mask=dmask, other=0.0)
    res = (vals > 0.5)
    tl.store(OUT + row * D + offs_d, res, mask=dmask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, padding_idx):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.padding_idx = padding_idx
        self.embedding = nn.Embedding(num_embeddings, embedding_dim, padding_idx=padding_idx)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xorig = x
        xf = x.contiguous().view(-1).unsqueeze(-1)
        D = self.embedding_dim
        N = xf.shape[0]
        out = torch.empty(N, D, dtype=torch.bool, device=xf.device)
        W = self.embedding.weight
        BLOCK_D = triton.next_power_of_2(D)
        _emb_gt_kernel[(N,)](W, xf, out, self.num_embeddings, D, BLOCK_D)
        return out.view(xorig.shape)
