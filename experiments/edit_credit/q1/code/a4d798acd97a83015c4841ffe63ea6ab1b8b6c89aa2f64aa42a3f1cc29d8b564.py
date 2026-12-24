import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _emb_mse_kernel(emb_ptr, x_ptr, target_ptr, out_ptr,
                    B, D,
                    BLOCK_B: tl.constexpr, BLOCK_D: tl.constexpr):
    pid = tl.program_id(0)
    offs_b = pid * BLOCK_B + tl.arange(0, BLOCK_B)
    offs_d = tl.arange(0, BLOCK_D)

    bmask = offs_b < B
    dmask = offs_d < D

    idx = tl.load(x_ptr + offs_b, mask=bmask, other=0)

    emb = tl.load(emb_ptr + idx[:, None] * D + offs_d[None, :],
                  mask=bmask[:, None] & dmask[None, :], other=0.0)
    tgt = tl.load(target_ptr + offs_b[:, None] * D + offs_d[None, :],
                  mask=bmask[:, None] & dmask[None, :], other=0.0)

    diff = emb.to(tl.float32) - tgt.to(tl.float32)
    sq = diff * diff
    s = tl.sum(sq)
    n = tl.sum(tl.where(bmask[:, None] & dmask[None, :], 1, 0))
    tl.store(out_ptr + pid, s)
    tl.store(out_ptr + pid + B, n.to(tl.float32))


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
        out = torch.empty(2 * B, device=x.device, dtype=torch.float32)
        BLOCK_D = triton.next_power_of_2(D)
        BLOCK_B = 16
        grid = (B // BLOCK_B,)
        _emb_mse_kernel[grid](weight, x, target, out, B, D,
                              BLOCK_B=BLOCK_B, BLOCK_D=BLOCK_D)
        total = torch.sum(out[:B])
        count = torch.sum(out[B:])
        return total / count
