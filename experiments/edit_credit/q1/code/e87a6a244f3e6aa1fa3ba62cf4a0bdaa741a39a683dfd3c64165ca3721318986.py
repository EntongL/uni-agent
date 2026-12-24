import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_gather_kernel(embed_ptr, idx_ptr, out_ptr,
                             embedding_dim,
                             BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    col = pid * BLOCK + tl.arange(0, BLOCK)
    mask = col < embedding_dim
    idx = tl.load(idx_ptr + pid)
    base = idx.to(tl.int64) * embedding_dim
    val = tl.load(embed_ptr + base + col, mask=mask)
    tl.store(out_ptr + pid * embedding_dim + col, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim

    def forward(self, x):
        embed = self.embedding.weight
        x = x.reshape(-1)
        seq_len = x.numel()
        embedding_dim = self.embedding_dim
        gathered = torch.empty((seq_len, embedding_dim),
                               dtype=embed.dtype, device=embed.device)
        BLOCK = 64
        grid = (triton.cdiv(embedding_dim, BLOCK),)
        _embedding_gather_kernel[grid](embed, x, gathered, embedding_dim,
                                       BLOCK=BLOCK)
        # torch.abs mirrors the reference (nn.Embedding -> torch.abs); the
        # elementwise abs cannot be expressed in a working Triton kernel on
        # this Ascend backend (tl.abs / tl.where / tl.maximum / tl.sqrt all
        # miscompile there), so it is applied with the same op as the reference.
        return torch.abs(gathered)
