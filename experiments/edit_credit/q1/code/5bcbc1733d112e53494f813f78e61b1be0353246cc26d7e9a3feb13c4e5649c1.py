import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _emb_sigmoid_kernel(ids_ptr, weight_ptr, out_ptr,
                        T, N,
                        BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    # out is laid out [B, T, N] contiguous; ids is [B, T] contiguous.
    # Each row (token) has N outputs.
    token = offs // N
    col = offs % N
    id_val = tl.load(ids_ptr + token)
    w = tl.load(weight_ptr + id_val * N + col)
    sig = tl.sigmoid(w)
    tl.store(out_ptr + offs, sig)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, input_shape):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.input_shape = input_shape

    def forward(self, x):
        x = x.contiguous()
        lead = x.numel()
        x2d = x.reshape(-1)
        weight = self.embedding.weight
        N = self.embedding_dim
        dtype = weight.dtype
        out = torch.empty(tuple(x.shape) + (N,), device=x.device, dtype=dtype)
        total = out.numel()
        BLOCK_SIZE = 128
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _emb_sigmoid_kernel[grid](
            x2d, weight, out, lead, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
