import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_mse_kernel(embedding_weight, x, target, out,
                           embedding_dim, num_elements,
                           BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    # each program handles one batch element
    idx = pid
    if idx < num_elements:
        row = tl.load(x + idx)
        cols = tl.arange(0, BLOCK)
        mask = cols < embedding_dim
        emb = tl.load(embedding_weight + row * embedding_dim + cols, mask=mask, other=0.0)
        tgt = tl.load(target + idx * embedding_dim + cols, mask=mask, other=0.0)
        diff = emb - tgt
        tl.store(out + idx * embedding_dim + cols, diff * diff, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, embedding_dim, num_embeddings, weight_initializer):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        if weight_initializer == "uniform":
            nn.init.uniform_(self.embedding.weight)
        elif weight_initializer == "normal":
            nn.init.normal_(self.embedding.weight)
        self._embedding_dim = embedding_dim

    def forward(self, x, target):
        batch_size = x.shape[0]
        embedding_dim = self._embedding_dim
        diff_sq = torch.empty(batch_size, embedding_dim, device=x.device, dtype=torch.float32)
        BLOCK = 16
        _embedding_mse_kernel[(batch_size,)](
            self.embedding.weight, x, target, diff_sq,
            embedding_dim, batch_size,
            BLOCK=BLOCK,
        )
        mse_loss = torch.mean(diff_sq)
        return mse_loss
