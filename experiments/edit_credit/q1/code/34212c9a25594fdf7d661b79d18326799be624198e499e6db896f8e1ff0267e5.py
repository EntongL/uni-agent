import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _emb_sigmoid_kernel(idx_ptr, weight_ptr, out_ptr,
                        num_idx, emb_dim,
                        BLOCK_I: tl.constexpr, BLOCK_D: tl.constexpr):
    pid_i = tl.program_id(0)
    pid_d = tl.program_id(1)
    offs_i = pid_i * BLOCK_I + tl.arange(0, BLOCK_I)
    offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)

    mask_i = offs_i < num_idx
    mask_d = offs_d < emb_dim
    mask2d = mask_i[:, None] & mask_d[None, :]

    idx = tl.load(idx_ptr + offs_i, mask=mask_i, other=0)
    w = tl.load(weight_ptr + idx[:, None] * emb_dim + offs_d[None, :], mask=mask2d, other=0.0)
    x = tl.sigmoid(w)
    tl.store(out_ptr + offs_i[:, None] * emb_dim + offs_d[None, :], x, mask=mask2d)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, input_shape):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.input_shape = input_shape
        self._num_embeddings = num_embeddings
        self._embedding_dim = embedding_dim

    def forward(self, x):
        idx = x.reshape(-1)
        idx_dev = idx.device
        idx_flat = idx.contiguous()
        num_idx = idx_flat.numel()
        emb_dim = self._embedding_dim
        out = torch.empty((num_idx, emb_dim), dtype=self.embedding.weight.dtype, device=idx_dev)

        weight = self.embedding.weight

        BLOCK_D = 128
        if emb_dim <= 128:
            BLOCK_D = max(16, triton.next_power_of_2(emb_dim))
        BLOCK_I = 32

        grid = (triton.cdiv(num_idx, BLOCK_I), triton.cdiv(emb_dim, BLOCK_D))
        _emb_sigmoid_kernel[grid](idx_flat, weight, out, num_idx, emb_dim,
                                  BLOCK_I=BLOCK_I, BLOCK_D=BLOCK_D)
        return out.view(x.shape + (emb_dim,))
