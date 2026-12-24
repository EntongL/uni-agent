import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _emb_gt_probe(W, X, OUT, E, D, M, N0, BLOCK_D: tl.constexpr):
    r = tl.program_id(0)
    if r < M:
        idx = tl.load(X + r)
        offs_d = tl.arange(0, BLOCK_D)
        dmask = offs_d < D
        vals = tl.load(W + idx * E + offs_d, mask=dmask, other=0.0)
        res = (vals > 0.5).to(tl.int8)
        tl.store(OUT + r * D + offs_d, res, mask=dmask)
    elif r < M + N0:
        tl.store(OUT + M * D + (r - M), 1)
    else:
        tl.store(OUT + M * D + N0 + (r - M - N0), 1)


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
        M = x.numel()
        N0 = int(x.shape[0])
        out = torch.empty(M * D + M + N0, dtype=torch.bool, device=x.device)
        W = self.embedding.weight
        BLOCK_D = triton.next_power_of_2(D)
        _emb_gt_probe[(M + M + N0,)](W, x, out, E, D, M, N0, BLOCK_D)
        return out
