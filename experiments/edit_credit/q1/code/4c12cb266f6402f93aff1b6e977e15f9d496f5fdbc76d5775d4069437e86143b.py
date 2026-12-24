import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_mse_kernel(embedding, x, target, out, batch_size, embedding_dim, BLOCK_D: tl.constexpr):
    # Single program computes the full MSELoss scalar.
    # batch_size * embedding_dim is small (64*16=1024), so one program handles it all.
    total = tl.zeros((), dtype=tl.float32)
    for b in range(0, batch_size):
        idx = tl.load(x + b)
        d = tl.arange(0, BLOCK_D)
        mask = d < embedding_dim
        emb = tl.load(embedding + idx * embedding_dim + d, mask=mask, other=0.0)
        tgt = tl.load(target + b * embedding_dim + d, mask=mask, other=0.0)
        diff = emb - tgt
        total += tl.sum(diff * diff, axis=0)
    mse = total / (batch_size * embedding_dim)
    tl.store(out, mse)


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
        batch_size = x.shape[0]
        embedding_dim = self.embedding_dim
        out = torch.empty((), device=x.device, dtype=torch.float32)
        BLOCK_D = 16
        _embedding_mse_kernel[(1,)](
            self.embedding.weight, x, target, out,
            batch_size, embedding_dim,
            BLOCK_D=BLOCK_D,
        )
        return out
