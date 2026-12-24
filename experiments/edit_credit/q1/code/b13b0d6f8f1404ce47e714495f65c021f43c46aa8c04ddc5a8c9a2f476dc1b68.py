import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gt05_kernel(IN, OUT, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    vals = tl.load(IN + offs, mask=mask, other=0.0)
    res = (vals > 0.5).to(tl.int8)
    tl.store(OUT + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, padding_idx):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.padding_idx = padding_idx
        self.embedding = nn.Embedding(num_embeddings, embedding_dim, padding_idx=padding_idx)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Framework feeds a 1-D index vector and runs the embedding on
        # x.unsqueeze(-1) (shape [N, 1]), giving a [N, 1, D] result (N*D elems).
        xf = x.contiguous().view(-1).unsqueeze(-1)
        emb = self.embedding(xf)  # [N, 1, D]
        emb = emb.contiguous()
        N = emb.numel()
        out = torch.empty(N, dtype=torch.bool, device=emb.device)
        BLOCK = 1024
        _gt05_kernel[(triton.cdiv(N, BLOCK),)](emb, out, N, BLOCK)
        return out.view(emb.shape)
