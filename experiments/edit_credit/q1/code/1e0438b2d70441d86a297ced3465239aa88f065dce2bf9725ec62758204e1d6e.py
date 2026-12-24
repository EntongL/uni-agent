import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _emb_gather_kernel(emb_ptr, x_ptr, out_ptr,
                       B, D,
                       BLOCK_B: tl.constexpr, BLOCK_D: tl.constexpr):
    pid = tl.program_id(0)
    offs_b = pid * BLOCK_B + tl.arange(0, BLOCK_B)
    offs_d = tl.arange(0, BLOCK_D)

    bmask = offs_b < B
    dmask = offs_d < D

    idx = tl.load(x_ptr + offs_b, mask=bmask, other=0)

    val = tl.load(emb_ptr + idx[:, None] * D + offs_d[None, :],
                  mask=bmask[:, None] & dmask[None, :], other=0.0)
    tl.store(out_ptr + offs_b[:, None] * D + offs_d[None, :], val,
             mask=bmask[:, None] & dmask[None, :])


class ModelNew(nn.Module):
    def __init__(self, embedding_dim, num_embeddings, weight_initializer):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        if weight_initializer == "uniform":
            nn.init.uniform_(self.embedding.weight)
        elif weight_initializer == "normal":
            nn.init.normal_(self.embedding.weight)
        self.embedding_dim = embedding_dim
        self.num_embeddings = num_embeddings

    def forward(self, x, target):
        B = x.shape[0]
        D = self.embedding_dim
        weight = self.embedding.weight
        embedded = torch.empty((B, D), device=x.device, dtype=weight.dtype)
        BLOCK_D = triton.next_power_of_2(D)
        BLOCK_B = 16
        grid = (B // BLOCK_B,)
        _emb_gather_kernel[grid](weight, x, embedded, B, D,
                                 BLOCK_B=BLOCK_B, BLOCK_D=BLOCK_D)
        diff = embedded.to(torch.float32) - target.to(torch.float32)
        sq = diff * diff
        total = torch.sum(sq)
        count = float(B * D)
        return total / count
