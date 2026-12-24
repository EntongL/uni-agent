import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_gt_kernel(
    indices_ptr,
    weights_ptr,
    out_ptr,
    num_embeddings,
    embedding_dim,
    seq_len,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_n = tl.program_id(0)
    n0 = pid_n * BLOCK_N
    n_end = tl.minimum(n0 + BLOCK_N, seq_len)
    for n in range(n0, n_end):
        idx = tl.load(indices_ptr + n).to(tl.int32)
        if idx < num_embeddings:
            row = idx * embedding_dim
            for d0 in range(0, embedding_dim, BLOCK_D):
                d = d0 + tl.arange(0, BLOCK_D)
                mask = d < embedding_dim
                vals = tl.load(weights_ptr + row + d, mask=mask, other=0.0)
                res = vals > 0.5
                tl.store(out_ptr + n * embedding_dim + d, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, padding_idx):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim, padding_idx=padding_idx)
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.padding_idx = padding_idx

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        BLOCK_N = 16
        BLOCK_D = 300
        grid = (16,)
        _embedding_gt_kernel[grid](
            x,
            self.embedding.weight,
            out,
            self.num_embeddings,
            self.embedding_dim,
            x.shape[-1],
            BLOCK_N=BLOCK_N,
            BLOCK_D=BLOCK_D,
        )
        return out
