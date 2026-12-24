import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_mse_fused_kernel(weight, x, target, result, embedding_dim, batch_size, BLOCK_B: tl.constexpr):
    total = tl.zeros((1,), dtype=tl.float32)
    rows = 0
    while rows < batch_size:
        r = rows + tl.arange(0, BLOCK_B)
        m = r < batch_size
        idx = tl.load(x + r, mask=m, other=0)
        emb = tl.load(weight + idx * embedding_dim + tl.arange(0, embedding_dim))
        tgt = tl.load(target + r * embedding_dim + tl.arange(0, embedding_dim), mask=m[:, None], other=0.0)
        diff = emb - tgt
        total += tl.sum(diff * diff, axis=1)
        rows += BLOCK_B
    tl.store(result, total / (batch_size * embedding_dim))


class ModelNew(nn.Module):
    def __init__(self, embedding_dim, num_embeddings, weight_initializer):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.num_embeddings = num_embeddings
        weight = torch.empty((num_embeddings, embedding_dim), dtype=torch.float32)
        if weight_initializer == "uniform":
            weight.uniform_(-1, 1)
        elif weight_initializer == "normal":
            weight.normal_()
        self.register_buffer("weight", weight)

    def forward(self, x, target):
        result = torch.empty((), dtype=torch.float32, device=x.device)
        _embedding_mse_fused_kernel[(1,)](
            self.weight, x, target, result, self.embedding_dim, x.shape[0],
            BLOCK_B=16,
        )
        return result
