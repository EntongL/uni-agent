import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_gt_kernel(embedding, x, out, embedding_dim, num_rows, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    if row >= num_rows:
        return
    idx = tl.load(x + row)
    cols = tl.arange(0, BLOCK)
    mask = cols < embedding_dim
    vals = tl.load(embedding + idx * embedding_dim + cols, mask=mask, other=0.0)
    result = vals > 0.5
    tl.store(out + row * embedding_dim + cols, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, padding_idx):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.padding_idx = padding_idx
        self.embedding = nn.Embedding(num_embeddings, embedding_dim, padding_idx=padding_idx)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty(x.shape + (self.embedding_dim,), device=x.device, dtype=torch.bool)
        weight = self.embedding.weight
        num_rows = x.numel()
        BLOCK = triton.next_power_of_2(self.embedding_dim)
        _embedding_gt_kernel[(num_rows,)](
            weight, x, out, self.embedding_dim, num_rows, BLOCK=BLOCK
        )
        return out
