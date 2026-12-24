import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embed_mse_kernel(
    w_ptr, x_ptr, target_ptr, out_ptr,
    B, D,
    BLOCK_B: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    offs_b = tl.arange(0, BLOCK_B)
    offs_d = tl.arange(0, BLOCK_D)
    bmask = offs_b < B
    idx = tl.load(x_ptr + offs_b, mask=bmask, other=0)
    # gather: w[idx[b], d]
    w = tl.load(w_ptr + idx[:, None] * D + offs_d[None, :], mask=bmask[:, None], other=0.0)
    t = tl.load(target_ptr + offs_b[:, None] * D + offs_d[None, :], mask=bmask[:, None], other=0.0)
    diff = w - t
    sq = diff * diff
    total = tl.sum(sq)
    tl.store(out_ptr, total / (B * D))


class ModelNew(nn.Module):
    def __init__(self, embedding_dim, num_embeddings, weight_initializer):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        if weight_initializer == "uniform":
            nn.init.uniform_(self.embedding.weight)
        elif weight_initializer == "normal":
            nn.init.normal_(self.embedding.weight)
        self.D = embedding_dim

    def forward(self, x, target):
        B = x.shape[0]
        D = self.D
        w = self.embedding.weight
        out = torch.empty((), dtype=w.dtype, device=w.device)
        BB = triton.next_power_of_2(B)
        BD = triton.next_power_of_2(D)
        _embed_mse_kernel[(1,)](w, x, target, out, B, D, BLOCK_B=BB, BLOCK_D=BD)
        return out
