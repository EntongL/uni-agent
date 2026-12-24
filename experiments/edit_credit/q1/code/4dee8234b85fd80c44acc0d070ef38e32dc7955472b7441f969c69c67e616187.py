import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embed_kernel(IDX, W, P0, P1, OUT, D: tl.constexpr):
    pid = tl.program_id(0)
    col = tl.arange(0, D)
    idx = tl.load(IDX + pid)
    row = tl.load(W + idx * D + col)
    row += tl.load(P0 + col)
    row += tl.load(P1 + col)
    tl.store(OUT + pid * D + col, row)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, param_dict):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.param_dict = nn.ParameterDict(param_dict)

    def forward(self, x):
        D = self.embedding_dim
        E = len(self.param_dict)
        assert E == 2
        names = list(self.param_dict.keys())
        p0 = self.param_dict[names[0]]
        p1 = self.param_dict[names[1]]
        W = self.embedding.weight  # [num_embeddings, D] contiguous
        out = torch.empty(x.shape[0], D, dtype=torch.float32, device=x.device)
        _embed_kernel[(x.shape[0],)](x, W, p0, p1, out, D=D)
        return out
