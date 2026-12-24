import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_abs_kernel(
    weight_ptr, index_ptr, out_ptr,
    embedding_dim, numel,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    idx = tl.load(index_ptr + row)
    cols = tl.arange(0, BLOCK)
    mask = cols < embedding_dim
    vals = tl.load(weight_ptr + idx * embedding_dim + cols, mask=mask)
    tl.store(out_ptr + row * embedding_dim + cols, tl.abs(vals), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)

    def forward(self, x):
        x = x.reshape(-1)
        out = torch.empty((x.numel(), self.embedding_dim),
                          dtype=torch.float32, device=x.device)
        weight = self.embedding.weight
        numel = x.numel()
        BLOCK = triton.next_power_of_2(self.embedding_dim)
        _embedding_abs_kernel[(numel,)](
            weight, x, out, self.embedding_dim, numel, BLOCK=BLOCK,
        )
        return out
