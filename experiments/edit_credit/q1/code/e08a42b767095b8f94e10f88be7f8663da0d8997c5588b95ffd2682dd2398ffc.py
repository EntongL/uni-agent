import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_grid_kernel(
    x1_ptr, x2_ptr, weight_ptr, out1_ptr, out2_ptr,
    height, width, embedding_dim,
    BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr, BLOCK_D: tl.constexpr,
):
    pid = tl.program_id(0)
    num_w_tiles = tl.cdiv(width, BLOCK_W)
    h_start = (pid // num_w_tiles) * BLOCK_H
    w_start = (pid % num_w_tiles) * BLOCK_W

    h_off = h_start + tl.arange(0, BLOCK_H)
    w_off = w_start + tl.arange(0, BLOCK_W)
    h_mask = h_off < height
    w_mask = w_off < width

    idx1 = tl.load(x1_ptr + h_off, mask=h_mask, other=0)  # [BLOCK_H]
    idx2 = tl.load(x2_ptr + w_off, mask=w_mask, other=0)  # [BLOCK_W]

    row = h_off[:, None] * width + w_off[None, :]  # [BLOCK_H, BLOCK_W]
    row_mask = h_mask[:, None] & w_mask[None, :]

    for d_start in range(0, embedding_dim, BLOCK_D):
        d_off = d_start + tl.arange(0, BLOCK_D)
        d_mask = d_off < embedding_dim

        emb1 = tl.load(weight_ptr + idx1[:, None] * embedding_dim + d_off[None, :],
                       mask=h_mask[:, None] & d_mask[None, :], other=0.0)  # [H, D]
        out1 = tl.broadcast_to(emb1[:, None, :], (BLOCK_H, BLOCK_W, BLOCK_D))
        ptr1 = out1_ptr + row[:, None] * embedding_dim + d_off[None, None, :]
        tl.store(ptr1, out1, mask=row_mask[:, None] & d_mask[None, None, :])

        emb2 = tl.load(weight_ptr + idx2[:, None] * embedding_dim + d_off[None, :],
                       mask=w_mask[:, None] & d_mask[None, :], other=0.0)  # [W, D]
        out2 = tl.broadcast_to(emb2[None, :, :], (BLOCK_H, BLOCK_W, BLOCK_D))
        ptr2 = out2_ptr + row[:, None] * embedding_dim + d_off[None, None, :]
        tl.store(ptr2, out2, mask=row_mask[:, None] & d_mask[None, None, :])


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, height, width):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.height = height
        self.width = width
        self.embedding_dim = embedding_dim

    def forward(self, x1, x2):
        weight = self.embedding.weight
        out1 = torch.empty((self.height, self.width, self.embedding_dim),
                           device=weight.device, dtype=weight.dtype)
        out2 = torch.empty((self.height, self.width, self.embedding_dim),
                           device=weight.device, dtype=weight.dtype)
        BLOCK_H = 16
        BLOCK_W = 16
        BLOCK_D = 32
        grid = ((self.height + BLOCK_H - 1) // BLOCK_H) * ((self.width + BLOCK_W - 1) // BLOCK_W),
        _embedding_grid_kernel[grid](
            x1, x2, weight, out1, out2,
            self.height, self.width, self.embedding_dim,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W, BLOCK_D=BLOCK_D,
        )
        return out1, out2
