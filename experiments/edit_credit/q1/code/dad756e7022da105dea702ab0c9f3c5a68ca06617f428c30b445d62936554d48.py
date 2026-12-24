import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_gt_kernel(w_ptr, idx_ptr, out_ptr, n_tokens,
                         embedding_dim: tl.constexpr,
                         BLOCK_SIZE: tl.constexpr):
    # One program handles BLOCK_SIZE tokens; each token gathers its full
    # embedding row (embedding_dim values) from the weight table.
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_tokens
    token = tl.load(idx_ptr + offs, mask=mask, other=0)
    d = tl.arange(0, embedding_dim)
    w = tl.load(w_ptr + token[:, None] * embedding_dim + d[None, :],
                mask=mask[:, None], other=0.0)
    res = w > 0.5
    tl.store(out_ptr + offs[:, None] * embedding_dim + d[None, :], res,
             mask=mask[:, None])


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, padding_idx):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim,
                                      padding_idx=padding_idx)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.embedding.weight
        dim = w.shape[1]
        out = torch.empty((x.shape[0], x.shape[1], dim),
                          dtype=torch.bool, device=x.device)
        n_tokens = x.numel()
        w = w.to(x.device)
        idx = x.reshape(-1).to(torch.int64)
        BLOCK_SIZE = 32
        grid = (triton.cdiv(n_tokens, BLOCK_SIZE),)
        _embedding_gt_kernel[grid](w, idx, out, n_tokens, dim,
                                   BLOCK_SIZE=BLOCK_SIZE)
        return out
