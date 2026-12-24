import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_gt_kernel(w_ptr, idx_ptr, out_ptr, n_tokens,
                         embedding_dim: tl.constexpr,
                         BLOCK_SIZE: tl.constexpr):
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


def _generate_embedding_weight(weight, padding_idx):
    nn.init.uniform_(weight, -1.0, 1.0)
    if padding_idx is not None:
        weight[padding_idx].zero_()
    return weight


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, padding_idx):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.padding_idx = padding_idx
        self.weight = nn.Parameter(
            torch.empty(num_embeddings, embedding_dim, dtype=torch.float32))
        _generate_embedding_weight(self.weight, padding_idx)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty((x.shape[0], x.shape[1], self.embedding_dim),
                          dtype=torch.bool, device=x.device)
        n_tokens = x.numel()
        w = self.weight.to(x.device)
        idx = x.reshape(-1).to(torch.int64)
        BLOCK_SIZE = 32
        grid = (triton.cdiv(n_tokens, BLOCK_SIZE),)
        _embedding_gt_kernel[grid](w, idx, out, n_tokens, self.embedding_dim,
                                   BLOCK_SIZE=BLOCK_SIZE)
        return out
