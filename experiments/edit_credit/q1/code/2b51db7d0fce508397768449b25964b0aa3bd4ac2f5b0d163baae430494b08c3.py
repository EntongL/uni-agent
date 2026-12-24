import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_mse_kernel(weight, x, target, out, embedding_dim, batch_size, BLOCK_DIM: tl.constexpr):
    # each program handles one batch element
    b = tl.program_id(0)
    idx = tl.load(x + b)
    dim = tl.arange(0, BLOCK_DIM)
    mask = dim < embedding_dim
    embedded = tl.load(weight + idx * embedding_dim + dim, mask=mask, other=0.0)
    tgt = tl.load(target + b * embedding_dim + dim, mask=mask, other=0.0)
    diff = embedded - tgt
    mse = tl.sum(diff * diff, axis=0) / embedding_dim
    # accumulate into out via atomic
    tl.atomic_add(out, mse)


class ModelNew(nn.Module):
    def __init__(self, embedding_dim, num_embeddings, weight_initializer):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        if weight_initializer == "uniform":
            nn.init.uniform_(self.embedding.weight)
        elif weight_initializer == "normal":
            nn.init.normal_(self.embedding.weight)
        self.embedding_dim = embedding_dim

    def forward(self, x, target):
        out = torch.zeros((), device=x.device, dtype=torch.float32)
        batch_size = x.shape[0]
        BLOCK_DIM = 16
        _embedding_mse_kernel[(batch_size,)](
            self.embedding.weight, x, target, out,
            self.embedding_dim, batch_size,
            BLOCK_DIM=BLOCK_DIM,
        )
        return out / batch_size
