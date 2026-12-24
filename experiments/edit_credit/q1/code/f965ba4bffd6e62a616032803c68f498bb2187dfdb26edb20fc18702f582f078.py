import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_mse_kernel(embedding, x, target, out, batch_size, embedding_dim, BLOCK_B: tl.constexpr, BLOCK_D: tl.constexpr):
    # Each program handles one batch element
    b = tl.program_id(0)
    if b < batch_size:
        idx = tl.load(x + b)
        d = tl.arange(0, BLOCK_D)
        mask = d < embedding_dim
        emb = tl.load(embedding + idx * embedding_dim + d, mask=mask, other=0.0)
        tgt = tl.load(target + b * embedding_dim + d, mask=mask, other=0.0)
        diff = emb - tgt
        # sum of squared diffs for this element
        ss = tl.sum(diff * diff, axis=0)
        # accumulate into out (scalar total sum of squares)
        tl.atomic_add(out, ss)


@triton.jit
def _finalize_kernel(out, total_count):
    # out holds sum of squares; mse = sum / total_count
    val = tl.load(out)
    tl.store(out, val / total_count)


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
        # zero out accumulator
        out = torch.zeros(1, device=x.device, dtype=torch.float32)
        BLOCK_D = 16
        grid = (batch_size,)
        _embedding_mse_kernel[grid](
            self.embedding.weight, x, target, out,
            batch_size, embedding_dim,
            BLOCK_B=1, BLOCK_D=BLOCK_D,
        )
        total_count = batch_size * embedding_dim
        _finalize_kernel[(1,)](out, total_count)
        return out
