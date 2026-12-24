import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_gt_kernel(
    indices_ptr,
    weights_ptr,
    out_ptr,
    embedding_dim,
    total,
    BLOCK_D: tl.constexpr,
    BLOCK_P: tl.constexpr,
):
    pid = tl.program_id(0)
    start = pid * BLOCK_P
    for i in range(start, total, tl.num_programs(0) * BLOCK_P):
        idx = tl.load(indices_ptr + i).to(tl.int32)
        row = idx * embedding_dim
        d = tl.arange(0, BLOCK_D)
        mask = d < embedding_dim
        vals = tl.load(weights_ptr + row + d, mask=mask, other=0.0)
        tl.store(out_ptr + i * embedding_dim + d, (vals > 0.5).to(tl.float32), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, padding_idx):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim, padding_idx=padding_idx)
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.padding_idx = padding_idx

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty(x.shape, dtype=torch.float32, device=x.device)
        _embedding_gt_kernel[(256,)](
            x,
            self.embedding.weight,
            out,
            self.embedding_dim,
            x.numel(),
            BLOCK_D=320,
            BLOCK_P=8,
        )
        return out
