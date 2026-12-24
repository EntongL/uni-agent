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
    # Each program handles a tile of the (height, width) grid.
    # grid_x[i, j] = x1[i], grid_y[i, j] = x2[j]
    pid = tl.program_id(0)
    num_w_tiles = tl.cdiv(width, BLOCK_W)
    h_start = (pid // num_w_tiles) * BLOCK_H
    w_start = (pid % num_w_tiles) * BLOCK_W

    h_off = h_start + tl.arange(0, BLOCK_H)
    w_off = w_start + tl.arange(0, BLOCK_W)
    h_mask = h_off < height
    w_mask = w_off < width

    # gather indices
    idx1 = tl.load(x1_ptr + h_off, mask=h_mask, other=0)  # [BLOCK_H]
    idx2 = tl.load(x2_ptr + w_off, mask=w_mask, other=0)  # [BLOCK_W]

    d_off = tl.arange(0, BLOCK_D)
    d_mask = d_off < embedding_dim

    # embeddings1: for each (i, j) -> weight[idx1[i], :]
    # shape [BLOCK_H, BLOCK_D]
    emb1 = tl.load(weight_ptr + idx1[:, None] * embedding_dim + d_off[None, :],
                   mask=h_mask[:, None] & d_mask[None, :], other=0.0)
    # broadcast to [BLOCK_H, BLOCK_W, BLOCK_D] and store
    out1 = tl.broadcast_to(emb1[:, None, :], (BLOCK_H, BLOCK_W, BLOCK_D))
    tl.store(out1_ptr + (h_off[:, None] * width + w_off[None, :]) * embedding_dim + d_off[None, None, :],
             out1,
             mask=h_mask[:, None] & w_mask[None, :] & d_mask[None, None, :])

    # embeddings2: for each (i, j) -> weight[idx2[j], :]
    emb2 = tl.load(weight_ptr + idx2[None, :] * embedding_dim + d_off[:, None],
                   mask=w_mask[None, :] & d_mask[:, None], other=0.0)
    out2 = tl.broadcast_to(emb2[None, :, :], (BLOCK_H, BLOCK_W, BLOCK_D))
    tl.store(out2_ptr + (h_off[:, None] * width + w_off[None, :]) * embedding_dim + d_off[None, None, :],
             out2,
             mask=h_mask[:, None] & w_mask[None, :] & d_mask[None, None, :])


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
        BLOCK_D = 256
        grid = (tl.cdiv(self.height, BLOCK_H) * tl.cdiv(self.width, BLOCK_W),)
        _embedding_grid_kernel[grid](
            x1, x2, weight, out1, out2,
            self.height, self.width, self.embedding_dim,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W, BLOCK_D=BLOCK_D,
        )
        return out1, out2
