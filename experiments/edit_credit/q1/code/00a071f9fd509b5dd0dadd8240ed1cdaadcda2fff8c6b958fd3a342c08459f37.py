import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_mse_kernel(weight, x, target, out, embedding_dim, batch_size):
    # one program computes the full MSE loss scalar
    # sum over all batch elements and dims of (embedded - target)^2 / (batch*dim)
    total = tl.zeros((), dtype=tl.float32)
    for b in range(0, batch_size):
        idx = tl.load(x + b)
        # load the embedding row for idx
        dims = tl.arange(0, embedding_dim)
        emb = tl.load(weight + idx * embedding_dim + dims)
        tgt = tl.load(target + b * embedding_dim + dims)
        diff = emb - tgt
        total += tl.sum(diff * diff)
    result = total / (batch_size * embedding_dim)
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
            self.embedding_dim, x.shape[0],
        )
        return out
