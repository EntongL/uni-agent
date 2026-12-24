import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_add_kernel(
    x_ptr,
    weight_ptr,
    out_ptr,
    input_dim,
    embedding_dim,
    batch_size,
    BLOCK_B: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid = tl.program_id(0)
    b_start = pid * BLOCK_B
    b_off = b_start + tl.arange(0, BLOCK_B)
    b_mask = b_off < batch_size
    idx = tl.load(x_ptr + b_off, mask=b_mask, other=0).to(tl.int64)
    d_off = tl.arange(0, BLOCK_D)
    d_mask = d_off < embedding_dim
    row = idx[:, None]
    col = d_off[None, :].to(tl.int64)
    mask = b_mask[:, None] & d_mask[None, :]
    vals = tl.load(weight_ptr + row * embedding_dim + col, mask=mask, other=0.0)
    result = vals + input_dim
    tl.store(out_ptr + row * embedding_dim + col, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, input_dim):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.input_dim = input_dim

    def forward(self, x):
        out = torch.empty((x.shape[0], self.embedding.weight.shape[1]),
                          device=x.device, dtype=self.embedding.weight.dtype)
        batch_size = x.shape[0]
        embedding_dim = self.embedding.weight.shape[1]
        BLOCK_B = 64
        BLOCK_D = 320
        grid = ((batch_size + BLOCK_B - 1) // BLOCK_B,)
        _embedding_add_kernel[grid](
            x,
            self.embedding.weight,
            out,
            self.input_dim,
            embedding_dim,
            batch_size,
            BLOCK_B=BLOCK_B,
            BLOCK_D=BLOCK_D,
        )
        return out
