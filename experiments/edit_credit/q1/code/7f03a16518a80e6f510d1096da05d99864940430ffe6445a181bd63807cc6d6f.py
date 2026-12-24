import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_gt_kernel(weight_ptr, idx_ptr, out_ptr,
                         embedding_dim, num_tokens,
                         BLOCK_D: tl.constexpr, BLOCK_T: tl.constexpr):
    pid_t = tl.program_id(0)
    d = tl.arange(0, BLOCK_D)
    dmask = d < embedding_dim
    base_t = pid_t * BLOCK_T
    for i in tl.static_range(BLOCK_T):
        t = base_t + i
        tmask = t < num_tokens
        idx = tl.load(idx_ptr + t, mask=tmask, other=0)
        w = tl.load(weight_ptr + idx * embedding_dim + d,
                    mask=dmask & tmask, other=0.0)
        out = (w > 0.5)
        tl.store(out_ptr + t * embedding_dim + d, out,
                 mask=dmask & tmask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, padding_idx):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.padding_idx = padding_idx
        self.embedding = nn.Embedding(num_embeddings, embedding_dim,
                                      padding_idx=padding_idx)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weight = self.embedding.weight
        embedding_dim = self.embedding_dim
        flat_idx = x.reshape(-1)
        num_tokens = flat_idx.numel()
        out = torch.empty(flat_idx.shape + (embedding_dim,),
                          dtype=torch.bool, device=x.device)
        BLOCK_D = triton.next_power_of_2(embedding_dim)
        BLOCK_T = 16
        grid = (triton.cdiv(num_tokens, BLOCK_T),)
        _embedding_gt_kernel[grid](weight, flat_idx, out,
                                   embedding_dim, num_tokens,
                                   BLOCK_D=BLOCK_D, BLOCK_T=BLOCK_T)
        return out
