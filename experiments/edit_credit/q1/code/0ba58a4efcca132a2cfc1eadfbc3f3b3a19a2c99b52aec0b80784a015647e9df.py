import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_clip_kernel(weight_ptr, idx_ptr, out_ptr, max_norm,
                           D, M, BLOCK_M: tl.constexpr, BLOCK_D: tl.constexpr):
    pid = tl.program_id(0)
    offs_m = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, BLOCK_D)
    m_mask = offs_m < M

    # Gather the embedding rows selected by x (Triton gather over the table).
    row = tl.load(idx_ptr + offs_m, mask=m_mask, other=0).to(tl.int64)
    base = row[:, None] * D + offs_d[None, :]
    w = tl.load(weight_ptr + base, mask=m_mask[:, None], other=0.0)

    # torch.clip(x, max=max_norm) == min(x, max_norm)
    w = tl.minimum(w, max_norm)

    tl.store(out_ptr + offs_m[:, None] * D + offs_d[None, :], w, mask=m_mask[:, None])


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, max_norm):
        super().__init__()
        self.num_embeddings = int(num_embeddings)
        self.embedding_dim = int(embedding_dim)
        self.max_norm = float(max_norm)
        self.weight = nn.Parameter(torch.empty(self.num_embeddings, self.embedding_dim, dtype=torch.float32))

    def forward(self, x):
        w = self.weight
        dev = x.device
        idx = x.reshape(-1).to(torch.int64)
        M = idx.numel()
        D = w.shape[1]
        out = torch.empty((M, D), dtype=w.dtype, device=dev)
        BLOCK_M = 16
        BLOCK_D = 32
        grid = ((M + BLOCK_M - 1) // BLOCK_M,)
        _embedding_clip_kernel[grid](w, idx, out, self.max_norm, D, M,
                                     BLOCK_M=BLOCK_M, BLOCK_D=BLOCK_D)
        return out.view(x.shape + (D,))
