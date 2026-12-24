import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_gt_kernel(
    x_ptr, table_ptr, out_ptr,
    seq_len, embedding_dim,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    idx = tl.load(x_ptr + row)
    cols = tl.arange(0, BLOCK)
    mask = cols < embedding_dim
    vals = tl.load(table_ptr + idx * embedding_dim + cols, mask=mask, other=0.0)
    result = vals > 0.5
    tl.store(out_ptr + row * embedding_dim + cols, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, padding_idx):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.padding_idx = padding_idx
        self.embedding = nn.Embedding(num_embeddings, embedding_dim, padding_idx=padding_idx)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty((x.shape[0], self.embedding_dim), dtype=torch.bool, device=x.device)
        BLOCK = triton.next_power_of_2(self.embedding_dim)
        _embedding_gt_kernel[(x.shape[0],)](
            x, self.embedding.weight, out,
            x.shape[1], self.embedding_dim,
            BLOCK=BLOCK,
        )
        return out
