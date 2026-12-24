import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_mse_kernel(
    W,          # pointer to embedding weight table (num_embeddings, embedding_dim)
    IDX,        # pointer to index tensor (batch_size,)
    TGT,        # pointer to target tensor (batch_size, embedding_dim)
    OUT,        # pointer to output scalar (1,)
    B,          # batch_size
    D,          # embedding_dim
    BLOCK_B: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid = tl.program_id(0)

    b_start = pid * BLOCK_B
    b_off = b_start + tl.arange(0, BLOCK_B)
    d_off = tl.arange(0, BLOCK_D)

    b_mask = b_off < B

    idx = tl.load(IDX + b_off, mask=b_mask, other=0)
    w_ptrs = W + idx[:, None] * D + d_off[None, :]
    tgt_ptrs = TGT + b_off[:, None] * D + d_off[None, :]

    w = tl.load(w_ptrs, mask=b_mask[:, None], other=0.0)
    t = tl.load(tgt_ptrs, mask=b_mask[:, None], other=0.0)

    diff = w - t
    sq = diff * diff
    # mask out-of-range batch rows from the sum
    valid = tl.where(b_mask[:, None], 1.0, 0.0)
    tile_sum = tl.sum(sq * valid)

    # total number of elements = B * D
    tl.atomic_add(OUT, tile_sum / (B * D))


class ModelNew(nn.Module):
    def __init__(self, embedding_dim, num_embeddings, weight_initializer):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.num_embeddings = num_embeddings
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        if weight_initializer == "uniform":
            nn.init.uniform_(self.embedding.weight)
        elif weight_initializer == "normal":
            nn.init.normal_(self.embedding.weight)

    def forward(self, x, target):
        x = x.contiguous()
        target = target.contiguous()
        B = x.shape[0]
        D = self.embedding_dim

        out = torch.zeros(1, dtype=target.dtype, device=target.device)

        BLOCK_D = triton.next_power_of_2(D)
        BLOCK_B = 4
        grid = (triton.cdiv(B, BLOCK_B),)

        _embedding_mse_kernel[grid](
            self.embedding.weight,
            x,
            target,
            out,
            B,
            D,
            BLOCK_B=BLOCK_B,
            BLOCK_D=BLOCK_D,
        )
        return out[0]
