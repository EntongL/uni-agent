import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_mse_kernel(weight, x, target, out, batch_size, EMBEDDING_DIM: tl.constexpr):
    # one program computes the full MSE loss scalar
    total = tl.zeros((), dtype=tl.float32)
    for b in range(0, batch_size):
        idx = tl.load(x + b)
        dims = tl.arange(0, EMBEDDING_DIM)
        emb = tl.load(weight + idx * EMBEDDING_DIM + dims)
        tgt = tl.load(target + b * EMBEDDING_DIM + dims)
        diff = emb - tgt
        total += tl.sum(diff * diff)
    result = total / (batch_size * EMBEDDING_DIM)
    tl.store(out, result)


class ModelNew(nn.Module):
    def __init__(self, embedding_dim, num_embeddings, weight_initializer):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.num_embeddings = num_embeddings
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        if weight_initializer == "uniform":
            nn.init.uniform_(self.embedding.weight)
        elif weight_initializer == "normal":
            nn.init.normal_(self.embedding.weight)

    def forward(self, x, target):
        out = torch.empty((), device=x.device, dtype=torch.float32)
        _embedding_mse_kernel[(1,)](
            self.embedding.weight, x, target, out,
            x.shape[0], self.embedding_dim,
        )
        return out
