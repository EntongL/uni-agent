import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_mse_kernel(weight, x, target, out, embedding_dim, batch_size, BLOCK_D: tl.constexpr):
    row = tl.program_id(0)
    idx = tl.load(x + row)
    d = tl.arange(0, BLOCK_D)
    mask = d < embedding_dim
    emb = tl.load(weight + idx * embedding_dim + d, mask=mask, other=0.0)
    tgt = tl.load(target + row * embedding_dim + d, mask=mask, other=0.0)
    diff = emb - tgt
    tl.store(out + row, tl.sum(diff * diff, axis=0) / embedding_dim)


@triton.jit
def _mean_kernel(out, result, batch_size):
    total = tl.sum(out)
    tl.store(result, total / batch_size)


class ModelNew(nn.Module):
    def __init__(self, embedding_dim, num_embeddings, weight_initializer):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.num_embeddings = num_embeddings
        weight = torch.randn(num_embeddings, embedding_dim, dtype=torch.float32)
        if weight_initializer == "uniform":
            torch.nn.init.uniform_(weight)
        elif weight_initializer == "normal":
            torch.nn.init.normal_(weight)
        self.weight = weight

    def forward(self, x, target):
        device = x.device
        batch_size = x.shape[0]
        embedding_dim = self.embedding_dim
        per_row = torch.empty(batch_size, dtype=torch.float32, device=device)
        result = torch.empty((), dtype=torch.float32, device=device)
        BLOCK_D = 32
        _embedding_mse_kernel[(batch_size,)](
            self.weight, x, target, per_row, embedding_dim, batch_size,
            BLOCK_D=BLOCK_D,
        )
        _mean_kernel[(1,)](per_row, result, batch_size)
        return result
