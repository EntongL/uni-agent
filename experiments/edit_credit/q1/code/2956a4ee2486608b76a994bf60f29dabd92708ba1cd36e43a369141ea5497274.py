import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embed_clip_kernel(w_ptr, idx_ptr, out_ptr, mn, D, BLOCK_D: tl.constexpr):
    # one output row per program; per-output-row lookup + torch.clip(max=) == min(v, mn)
    p = tl.program_id(0)
    offs_d = tl.arange(0, BLOCK_D)
    md = offs_d < D
    idx = tl.load(idx_ptr + p).to(tl.int32)
    v = tl.load(w_ptr + idx * D + offs_d, mask=md, other=0.0)
    v = tl.minimum(v, mn)          # fp32 scalar (mn) vs fp32 v -> fp32 (matches torch.clip fp32)
    tl.store(out_ptr + p * D + offs_d, v, mask=md)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, max_norm):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.num_embeddings = int(num_embeddings)
        self.embedding_dim = int(embedding_dim)
        self.max_norm = float(max_norm)

    def forward(self, x):
        x = x.contiguous()
        w = self.embedding.weight
        D = int(self.embedding_dim)
        NE = int(x.numel())
        xint = x.reshape(-1).to(torch.int64).contiguous()
        out = torch.empty(NE, D, device=x.device, dtype=w.dtype)
        mn = torch.tensor([self.max_norm], device=x.device, dtype=torch.float32)
        BLOCK_D = 16 if D <= 16 else (32 if D <= 32 else 64)
        _embed_clip_kernel[(NE,)](w, xint, out, mn, D, BLOCK_D=BLOCK_D)
        return out.view(x.shape)
